from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks, Depends
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from typing import List
import os
import logging
import time
from contextlib import asynccontextmanager
from datetime import datetime

from app.config import settings
from app.models import (
    SearchRequest,
    SearchResponse,
    IndexResponse,
    StatusResponse,
    HealthResponse,
    CleanupResponse,
    ErrorResponse,
    CollectionInfo,
)
from app.services import ServiceManager, MemoryManager

# Configure logging
logging.basicConfig(
    level=getattr(logging, settings.log_level), format=settings.log_format
)
logger = logging.getLogger(__name__)
service_manager = ServiceManager()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan management"""
    logger.info(f"Starting {settings.app_name} v{settings.app_version}")
    yield

    # Cleanup on shutdown
    logger.info("Shutting down application...")
    service_manager.cleanup_all()
    logger.info("Cleanup completed")


# Initialize FastAPI app
app = FastAPI(
    title=settings.app_name,
    description="API for visual search in PDF documents using ColPali/ColQwen models",
    version=settings.app_version,
    lifespan=lifespan,
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Exception handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            error=exc.detail,
            detail=str(exc.detail),
            status_code=exc.status_code,
            timestamp=datetime.now().isoformat(),
        ).dict(),
    )


@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error="Internal Server Error",
            detail=str(exc),
            status_code=500,
            timestamp=datetime.now().isoformat(),
        ).dict(),
    )


# Dependency for file validation
def validate_files(files: List[UploadFile] = File(...)):
    """Validate uploaded files"""
    if len(files) > settings.max_files_per_request:
        raise HTTPException(
            status_code=400,
            detail=f"Too many files. Maximum {settings.max_files_per_request} files allowed per request.",
        )

    pdf_files = []
    total_size = 0

    for file in files:
        if not file.filename.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=400,
                detail=f"Invalid file type: {file.filename}. Only PDF files are allowed.",
            )

        # Note: file.size might not be available in all cases
        # You might need to read and calculate size if needed
        pdf_files.append(file)

    return pdf_files


# Routes
@app.get("/", response_model=StatusResponse)
async def root():
    """Health check and status endpoint"""
    collections = service_manager.list_collections()

    return StatusResponse(
        status="healthy",
        active_collections=collections,
        memory_usage=MemoryManager.get_memory_usage(),
        uptime=service_manager.get_uptime(),
        version=settings.app_version,
    )


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Detailed health check endpoint"""
    import torch

    return HealthResponse(
        status="healthy",
        version=settings.app_version,
        models_available=settings.supported_models,
        gpu_available=torch.cuda.is_available(),
        memory_usage=MemoryManager.get_memory_usage(),
    )


@app.get("/models")
async def get_supported_models():
    """Get list of supported models"""
    return {
        "supported_models": settings.supported_models,
        "default_model": settings.default_model,
    }


@app.post("/index", response_model=IndexResponse)
async def index_pdfs(
    files: List[UploadFile] = Depends(validate_files),
    collection_name: str = "default",
    model_name: str = settings.default_model,
    force_reindex: bool = False,
    background_tasks: BackgroundTasks = None,
):
    """
    Upload PDF files and index them for visual search
    """
    start_time = time.time()

    # Validate model
    if model_name not in settings.supported_models:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported model: {model_name}. Supported models: {settings.supported_models}",
        )

    # Create temporary directory
    temp_id, temp_dir = service_manager.create_temp_dir()

    try:
        # Save uploaded files
        saved_files = []
        for file in files:
            file_content = await file.read()
            file_path = os.path.join(temp_dir, file.filename)
            with open(file_path, "wb") as buffer:
                buffer.write(file_content)
            saved_files.append(file_path)
            logger.info(f"Saved file: {file.filename} ({len(file_content)} bytes)")

        # Create or get service
        service = service_manager.create_service(
            collection_name=collection_name,
            model_name=model_name,
            force_reindex=force_reindex,
        )

        # Index PDFs
        total_pages = 0
        for file_path in saved_files:
            try:
                # Extract and count pages before indexing
                image_paths = service.extract_pdf_pages(file_path)
                total_pages += len(image_paths)
            except Exception as e:
                logger.error(f"Error processing {file_path}: {e}")
                continue

        # Index all files in the temp directory
        try:
            service.index_pdf_folder(temp_dir, force_reindex=force_reindex)
        except Exception as e:
            logger.error(f"Indexing failed: {e}")
            raise HTTPException(status_code=500, detail=f"Indexing failed: {str(e)}")

        processing_time = time.time() - start_time

        # Schedule cleanup of temp directory
        if background_tasks:
            background_tasks.add_task(service_manager.cleanup_temp_dir, temp_id)
            background_tasks.add_task(MemoryManager.cleanup_memory)

        return IndexResponse(
            message=f"Successfully indexed {len(saved_files)} PDF files with {total_pages} pages",
            collection_name=collection_name,
            model_name=model_name,
            total_files=len(saved_files),
            total_pages=total_pages,
            processing_time=processing_time,
            success=True,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Unexpected error during indexing: {e}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

    finally:
        # Cleanup temp directory if not scheduled for background cleanup
        if temp_id in service_manager.temp_dirs:
            service_manager.cleanup_temp_dir(temp_id)


@app.post("/search", response_model=SearchResponse)
async def search_documents(request: SearchRequest):
    """
    Search for documents using visual similarity
    """
    start_time = time.time()

    # Validate model
    if request.model_name not in settings.supported_models:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported model: {request.model_name}. Supported models: {settings.supported_models}",
        )

    # Find service
    service = service_manager.get_service(request.model_name, request.collection_name)
    if service is None:
        raise HTTPException(
            status_code=404,
            detail=f"Collection '{request.collection_name}' with model '{request.model_name}' not found. Please index documents first.",
        )

    try:
        # Perform search
        results = service.search(request.query, topk=request.topk)

        processing_time = time.time() - start_time

        return SearchResponse(
            results=results,
            query=request.query,
            total_results=len(results),
            processing_time=processing_time,
            collection_name=request.collection_name,
            model_name=request.model_name,
        )

    except Exception as e:
        logger.error(f"Search failed: {e}")
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")


@app.delete("/collection/{collection_name}")
async def delete_collection(
    collection_name: str, model_name: str = settings.default_model
):
    """
    Delete a collection and free up resources
    """
    if model_name not in settings.supported_models:
        raise HTTPException(status_code=400, detail=f"Unsupported model: {model_name}")

    service = service_manager.get_service(model_name, collection_name)
    if service is None:
        raise HTTPException(
            status_code=404,
            detail=f"Collection '{collection_name}' with model '{model_name}' not found",
        )

    try:
        success = service_manager.delete_service(model_name, collection_name)
        if success:
            return {"message": f"Collection '{collection_name}' deleted successfully"}
        else:
            raise HTTPException(status_code=500, detail="Failed to delete collection")

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error deleting collection: {e}")
        raise HTTPException(
            status_code=500, detail=f"Failed to delete collection: {str(e)}"
        )


@app.get("/collections", response_model=List[CollectionInfo])
async def list_collections():
    """
    List all active collections
    """
    try:
        collections = service_manager.list_collections()
        return collections
    except Exception as e:
        logger.error(f"Error listing collections: {e}")
        raise HTTPException(
            status_code=500, detail=f"Failed to list collections: {str(e)}"
        )


@app.post("/cleanup", response_model=CleanupResponse)
async def manual_cleanup():
    """
    Manually trigger cleanup of temporary files and memory
    """
    try:
        start_memory = MemoryManager.get_memory_usage()

        # Clean up temp directories
        cleaned_dirs = service_manager.cleanup_all_temp_dirs()

        # Force memory cleanup
        MemoryManager.cleanup_memory()

        end_memory = MemoryManager.get_memory_usage()
        freed_memory = start_memory.get("system_memory_used_gb", 0) - end_memory.get(
            "system_memory_used_gb", 0
        )
        freed_memory_mb = freed_memory * 1024  # Convert to MB

        return CleanupResponse(
            message="Cleanup completed successfully",
            cleaned_temp_dirs=cleaned_dirs,
            freed_memory_mb=freed_memory_mb,
            timestamp=datetime.now().isoformat(),
        )
    except Exception as e:
        logger.error(f"Cleanup failed: {e}")
        raise HTTPException(status_code=500, detail=f"Cleanup failed: {str(e)}")


@app.get("/stats")
async def get_statistics():
    """
    Get detailed application statistics
    """
    try:
        collections = service_manager.list_collections()
        memory_usage = MemoryManager.get_memory_usage()

        total_pdfs = sum(col.indexed_pdfs for col in collections)
        total_images = sum(col.total_images for col in collections)

        return {
            "uptime_seconds": service_manager.get_uptime(),
            "total_collections": len(collections),
            "total_indexed_pdfs": total_pdfs,
            "total_indexed_images": total_images,
            "active_temp_dirs": len(service_manager.temp_dirs),
            "memory_usage": memory_usage,
            "supported_models": settings.supported_models,
            "collections": collections,
        }
    except Exception as e:
        logger.error(f"Error getting statistics: {e}")
        raise HTTPException(
            status_code=500, detail=f"Failed to get statistics: {str(e)}"
        )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
        workers=settings.workers,
        timeout_keep_alive=settings.timeout_keep_alive,
    )
