from pydantic import BaseModel, Field, validator
from typing import List, Optional, Dict
from config import settings


class IndexRequest(BaseModel):
    collection_name: str = Field(
        ...,
        min_length=1,
        max_length=50,
        description="Name of the collection to create/use",
    )
    model_name: str = Field(
        default=settings.default_model, description="Model to use for indexing"
    )
    force_reindex: bool = Field(
        default=False, description="Force reindexing even if collection exists"
    )

    @validator("model_name")
    def validate_model_name(cls, v):
        if v not in settings.supported_models:
            raise ValueError(f"Model must be one of: {settings.supported_models}")
        return v

    @validator("collection_name")
    def validate_collection_name(cls, v):
        # Only allow alphanumeric and underscores
        if not v.replace("_", "").replace("-", "").isalnum():
            raise ValueError(
                "Collection name must contain only alphanumeric characters, hyphens, and underscores"
            )
        return v


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500, description="Search query")
    model_name: str = Field(
        default=settings.default_model, description="Model name used for indexing"
    )
    collection_name: str = Field(
        ..., min_length=1, description="Collection name to search in"
    )
    topk: int = Field(
        default=settings.default_topk,
        ge=1,
        le=settings.max_topk,
        description="Number of top results to return",
    )

    @validator("model_name")
    def validate_model_name(cls, v):
        if v not in settings.supported_models:
            raise ValueError(f"Model must be one of: {settings.supported_models}")
        return v


class SearchResult(BaseModel):
    image_path: str
    score: float
    doc_id: int
    filename: str
    page_number: Optional[int] = None
    pdf_name: Optional[str] = None


class SearchResponse(BaseModel):
    results: List[SearchResult]
    query: str
    total_results: int
    processing_time: float
    collection_name: str
    model_name: str


class IndexResponse(BaseModel):
    message: str
    collection_name: str
    model_name: str
    total_files: int
    total_pages: int
    processing_time: float
    success: bool = True


class CollectionInfo(BaseModel):
    collection_name: str
    model_name: str
    indexed_pdfs: int
    total_images: int
    created_at: Optional[str] = None
    last_updated: Optional[str] = None


class StatusResponse(BaseModel):
    status: str
    active_collections: List[CollectionInfo]
    memory_usage: Dict[str, float]
    uptime: float
    version: str


class ErrorResponse(BaseModel):
    error: str
    detail: str
    status_code: int
    timestamp: str


class HealthResponse(BaseModel):
    status: str
    version: str
    models_available: List[str]
    gpu_available: bool
    memory_usage: Dict[str, float]


class CleanupResponse(BaseModel):
    message: str
    cleaned_temp_dirs: int
    freed_memory_mb: float
    timestamp: str
