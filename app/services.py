import os
import logging
import shutil
import time
import gc
import torch
import tempfile
import uuid
import psutil
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from datetime import datetime

from pdf2image import convert_from_path
from pymilvus import MilvusClient, DataType
import numpy as np
import concurrent.futures
from colpali_engine.models import ColPali
from colpali_engine.models.paligemma.colpali.processing_colpali import ColPaliProcessor

try:
    from colpali_engine.models import ColQwen2_5, ColQwen2_5_Processor

    COLQWEN_AVAILABLE = True
except ImportError:
    COLQWEN_AVAILABLE = False

from colpali_engine.utils.torch_utils import ListDataset, get_torch_device
from torch.utils.data import DataLoader
from tqdm import tqdm
from PIL import Image

from config import settings
from models import SearchResult, CollectionInfo

logger = logging.getLogger(__name__)


class MemoryManager:
    """Handles memory management and cleanup operations"""

    @staticmethod
    def cleanup_memory():
        """Force garbage collection and clear GPU cache"""
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

    @staticmethod
    def get_memory_usage() -> Dict[str, float]:
        """Get current memory usage statistics"""
        memory = psutil.virtual_memory()
        memory_usage = {
            "system_memory_used_gb": memory.used / (1024**3),
            "system_memory_available_gb": memory.available / (1024**3),
            "system_memory_percent": memory.percent,
        }

        if torch.cuda.is_available():
            memory_usage.update(
                {
                    "gpu_memory_allocated_gb": torch.cuda.memory_allocated()
                    / (1024**3),
                    "gpu_memory_reserved_gb": torch.cuda.memory_reserved()
                    / (1024**3),
                    "gpu_memory_free_gb": (
                        torch.cuda.get_device_properties(0).total_memory
                        - torch.cuda.memory_reserved()
                    )
                    / (1024**3),
                }
            )

        return memory_usage

    @staticmethod
    def cleanup_temp_directory(temp_dir: str) -> bool:
        """Clean up temporary directory"""
        try:
            if os.path.exists(temp_dir):
                shutil.rmtree(temp_dir)
                logger.info(f"Cleaned up temporary directory: {temp_dir}")
                return True
            return False
        except Exception as e:
            logger.error(f"Error cleaning up temp directory {temp_dir}: {e}")
            return False


class MilvusColbertRetriever:
    """Milvus-based ColBERT retriever (your existing implementation)"""

    def __init__(self, milvus_client, collection_name, dim=128):
        self.collection_name = collection_name
        self.client = milvus_client
        if self.client.has_collection(collection_name=self.collection_name):
            try:
                self.client.load_collection(collection_name)
            except Exception as e:
                logger.warning(f"Could not load existing collection: {e}")
        self.dim = dim

    def create_collection(self):
        try:
            if self.client.has_collection(collection_name=self.collection_name):
                logger.info(f"Dropping existing collection: {self.collection_name}")
                self.client.drop_collection(collection_name=self.collection_name)
        except Exception as e:
            logger.warning(f"Error dropping collection: {e}")

        schema = self.client.create_schema(
            auto_id=True,
            enable_dynamic_fields=True,
        )
        schema.add_field(field_name="pk", datatype=DataType.INT64, is_primary=True)
        schema.add_field(
            field_name="vector", datatype=DataType.FLOAT_VECTOR, dim=self.dim
        )
        schema.add_field(field_name="seq_id", datatype=DataType.INT16)
        schema.add_field(field_name="doc_id", datatype=DataType.INT64)
        schema.add_field(field_name="doc", datatype=DataType.VARCHAR, max_length=65535)

        self.client.create_collection(
            collection_name=self.collection_name, schema=schema
        )
        logger.info(f"Successfully created collection: {self.collection_name}")

    def create_index(self):
        try:
            self.client.release_collection(collection_name=self.collection_name)
        except Exception as e:
            logger.warning(f"Error releasing collection: {e}")

        try:
            self.client.drop_index(
                collection_name=self.collection_name, index_name="vector_index"
            )
        except Exception as e:
            logger.debug(f"Index might not exist: {e}")

        index_params = self.client.prepare_index_params()
        index_params.add_index(
            field_name="vector",
            index_name="vector_index",
            index_type="IVF_FLAT",
            metric_type="IP",
            params={"nlist": 128},
        )

        self.client.create_index(
            collection_name=self.collection_name, index_params=index_params, sync=True
        )
        logger.info("Successfully created vector index")

    def search(self, data, topk):
        search_params = {"metric_type": "IP", "params": {}}
        results = self.client.search(
            self.collection_name,
            data,
            limit=50,
            output_fields=["vector", "seq_id", "doc_id"],
            search_params=search_params,
        )

        doc_ids = set()
        for r_id in range(len(results)):
            for r in range(len(results[r_id])):
                doc_ids.add(results[r_id][r]["entity"]["doc_id"])

        scores = []

        def rerank_single_doc(doc_id, data, client, collection_name):
            doc_colbert_vecs = client.query(
                collection_name=collection_name,
                filter=f"doc_id in [{doc_id}]",
                output_fields=["seq_id", "vector", "doc"],
                limit=1000,
            )
            if not doc_colbert_vecs:
                return (0.0, doc_id)

            doc_vecs = np.vstack(
                [doc_colbert_vecs[i]["vector"] for i in range(len(doc_colbert_vecs))]
            )
            score = np.dot(data, doc_vecs.T).max(1).sum()
            return (score, doc_id)

        with concurrent.futures.ThreadPoolExecutor(max_workers=50) as executor:
            futures = {
                executor.submit(
                    rerank_single_doc, doc_id, data, self.client, self.collection_name
                ): doc_id
                for doc_id in doc_ids
            }
            for future in concurrent.futures.as_completed(futures):
                try:
                    score, doc_id = future.result()
                    scores.append((score, doc_id))
                except Exception as e:
                    logger.warning(f"Error in reranking: {e}")

        scores.sort(key=lambda x: x[0], reverse=True)
        return scores[:topk] if len(scores) >= topk else scores

    def insert(self, data):
        colbert_vecs = [vec for vec in data["colbert_vecs"]]
        seq_length = len(colbert_vecs)
        doc_ids = [data["doc_id"] for i in range(seq_length)]
        seq_ids = list(range(seq_length))
        docs = [""] * seq_length
        docs[0] = data["filepath"]

        self.client.insert(
            self.collection_name,
            [
                {
                    "vector": colbert_vecs[i],
                    "seq_id": seq_ids[i],
                    "doc_id": doc_ids[i],
                    "doc": docs[i],
                }
                for i in range(seq_length)
            ],
        )


class PDFVisualSearchService:
    """Enhanced PDF Visual Search Service with better error handling and management"""

    def __init__(
        self,
        milvus_uri: str = None,
        collection_name: str = "default",
        model_name: str = settings.default_model,
        output_dir: str = None,
        device: str = settings.device,
        reset_database: bool = True,
    ):

        self.collection_name = collection_name
        self.model_name = model_name
        self.created_at = datetime.now().isoformat()
        self.last_updated = self.created_at

        if milvus_uri is None:
            safe_model_name = model_name.replace("/", "_").replace(".", "_")
            milvus_uri = (
                f"{settings.milvus_db_prefix}{collection_name}_{safe_model_name}.db"
            )

        if output_dir is None:
            output_dir = f"{settings.images_dir_prefix}{collection_name}"

        self.milvus_uri = milvus_uri
        self.output_dir = Path(output_dir)
        self.device = get_torch_device(device)

        # Ensure database is writable
        logger.info(f"Setting up database: {milvus_uri}")
        self._ensure_database_writable(milvus_uri)

        # Initialize Milvus client
        try:
            self.client = MilvusClient(uri=milvus_uri)
            logger.info(f"Connected to Milvus database: {milvus_uri}")
        except Exception as e:
            logger.error(f"Failed to connect to Milvus: {e}")
            raise

        self.retriever = MilvusColbertRetriever(
            milvus_client=self.client, collection_name=collection_name
        )

        # Load model and processor
        self.model = None
        self.processor = None
        self._load_model()

        # Verify model loaded correctly
        if self.model is None or self.processor is None:
            raise ValueError("Failed to load model and processor")

        # Track indexed files
        self.image_paths: Dict[int, str] = {}
        self.indexed_pdfs: set = set()

        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _ensure_database_writable(self, db_path: str, max_retries: int = 3):
        """Ensure the database file is writable, with retries"""
        for attempt in range(max_retries):
            try:
                if os.path.exists(db_path):
                    if os.path.isdir(db_path):
                        shutil.rmtree(db_path)
                        logger.info(f"Removed database directory: {db_path}")
                    else:
                        os.remove(db_path)
                        logger.info(f"Removed database file: {db_path}")

                db_base = Path(db_path).stem
                db_dir = Path(db_path).parent
                for file in db_dir.glob(f"{db_base}*"):
                    try:
                        if file.is_dir():
                            shutil.rmtree(file)
                        else:
                            file.unlink()
                        logger.info(f"Removed related file: {file}")
                    except Exception as e:
                        logger.warning(f"Could not remove {file}: {e}")

                time.sleep(1)

                test_client = MilvusClient(uri=db_path)
                test_client.close()
                logger.info(f"Database path {db_path} is now accessible")
                return True

            except Exception as e:
                logger.warning(f"Attempt {attempt + 1} failed: {e}")
                if attempt < max_retries - 1:
                    time.sleep(2)
                else:
                    raise Exception(
                        f"Could not make database writable after {max_retries} attempts"
                    )

    def _load_model(self):
        """Load the model and processor with fallback options"""
        logger.info(f"Loading model: {self.model_name}")

        # Try ColQwen2.5 first if requested and available
        if "colqwen" in self.model_name.lower() and COLQWEN_AVAILABLE:
            try:
                logger.info("Loading ColQwen2.5 model...")
                self.model = ColQwen2_5.from_pretrained(
                    self.model_name,
                    torch_dtype=torch.bfloat16,
                    device_map=self.device,
                    trust_remote_code=True,
                ).eval()

                self.processor = ColQwen2_5_Processor.from_pretrained(
                    self.model_name, trust_remote_code=True
                )
                logger.info("ColQwen2.5 model loaded successfully")
                return
            except Exception as e:
                logger.error(f"Failed to load ColQwen2.5: {e}")
                logger.info("Falling back to ColPali...")

        # Fallback to ColPali
        try:
            fallback_model = "vidore/colpali-v1.2"
            logger.info(f"Loading ColPali model: {fallback_model}")

            self.model = ColPali.from_pretrained(
                fallback_model,
                torch_dtype=torch.bfloat16,
                device_map=self.device,
            ).eval()

            self.processor = ColPaliProcessor.from_pretrained(fallback_model)
            logger.info("ColPali model loaded successfully")

        except Exception as e:
            logger.error(f"Failed to load ColPali model: {e}")
            raise

    def extract_pdf_pages(self, pdf_path: str) -> List[str]:
        """Extract pages from PDF and save as images"""
        pdf_path = Path(pdf_path)
        pdf_name = pdf_path.stem

        # Create subdirectory for this PDF
        pdf_output_dir = self.output_dir / pdf_name
        pdf_output_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"Extracting pages from {pdf_path}")
        try:
            images = convert_from_path(str(pdf_path))
        except Exception as e:
            logger.error(f"Failed to extract pages from {pdf_path}: {e}")
            return []

        image_paths = []
        for i, image in enumerate(images):
            image_path = pdf_output_dir / f"page_{i + 1}.png"
            image.save(str(image_path), "PNG")
            image_paths.append(str(image_path))

        logger.info(f"Extracted {len(image_paths)} pages from {pdf_path}")
        return image_paths

    def process_images(self, image_paths: List[str]) -> List[torch.Tensor]:
        """Process images through the model to get embeddings"""
        logger.info(f"Processing {len(image_paths)} images")

        if self.model is None or self.processor is None:
            logger.error("Model or processor is None!")
            return []

        try:
            images = [Image.open(path) for path in image_paths]
        except Exception as e:
            logger.error(f"Failed to load images: {e}")
            return []

        try:
            dataloader = DataLoader(
                dataset=ListDataset[Image.Image](images),
                batch_size=1,
                shuffle=False,
                collate_fn=lambda x: self.processor.process_images(x),
            )

            embeddings = []
            for batch_doc in tqdm(dataloader, desc="Processing images"):
                with torch.no_grad():
                    batch_doc = {
                        k: v.to(self.model.device) for k, v in batch_doc.items()
                    }
                    embeddings_doc = self.model(**batch_doc)
                embeddings.extend(list(torch.unbind(embeddings_doc.to("cpu"))))

            logger.info(f"Generated {len(embeddings)} embeddings")
            return embeddings

        except Exception as e:
            logger.error(f"Error in process_images: {e}")
            return []

    def index_pdf_folder(self, pdf_folder: str, force_reindex: bool = False):
        """Index all PDFs in a folder"""
        pdf_folder = Path(pdf_folder)

        if not pdf_folder.exists():
            raise ValueError(f"PDF folder does not exist: {pdf_folder}")

        pdf_files = list(pdf_folder.glob("*.pdf"))
        if not pdf_files:
            raise ValueError(f"No PDF files found in: {pdf_folder}")

        logger.info(f"Found {len(pdf_files)} PDF files")

        # Always create collection for new database
        logger.info("Creating new collection")
        try:
            self.retriever.create_collection()
            self.retriever.create_index()
            self.indexed_pdfs.clear()
            self.image_paths.clear()
        except Exception as e:
            logger.error(f"Failed to create collection: {e}")
            raise

        doc_id = 0

        for pdf_file in pdf_files:
            try:
                logger.info(f"Processing PDF: {pdf_file}")

                # Extract pages
                image_paths = self.extract_pdf_pages(str(pdf_file))
                if not image_paths:
                    logger.warning(f"No pages extracted from {pdf_file}")
                    continue

                # Process images
                embeddings = self.process_images(image_paths)
                if not embeddings:
                    logger.warning(f"No embeddings generated for {pdf_file}")
                    continue

                # Index each page
                for i, (image_path, embedding) in enumerate(
                    zip(image_paths, embeddings)
                ):
                    current_doc_id = doc_id + i

                    data = {
                        "colbert_vecs": embedding.float().numpy(),
                        "doc_id": current_doc_id,
                        "filepath": image_path,
                    }

                    try:
                        self.retriever.insert(data)
                        self.image_paths[current_doc_id] = image_path
                    except Exception as e:
                        logger.error(f"Failed to insert data for {image_path}: {e}")
                        continue

                doc_id += len(image_paths)
                self.indexed_pdfs.add(str(pdf_file))
                logger.info(
                    f"Successfully indexed {pdf_file} with {len(image_paths)} pages"
                )

            except Exception as e:
                logger.error(f"Error processing {pdf_file}: {e}")
                continue

        self.last_updated = datetime.now().isoformat()
        logger.info(f"Indexing complete. Total images indexed: {len(self.image_paths)}")

    def search(self, query: str, topk: int = 5) -> List[SearchResult]:
        """Search for images matching the query"""
        if not self.image_paths:
            raise ValueError("No images indexed. Please run index_pdf_folder first.")

        logger.info(f"Searching for: {query}")

        # Process query
        dataloader = DataLoader(
            dataset=ListDataset[str]([query]),
            batch_size=1,
            shuffle=False,
            collate_fn=lambda x: self.processor.process_queries(x),
        )

        query_embeddings = []
        for batch_query in dataloader:
            with torch.no_grad():
                batch_query = {
                    k: v.to(self.model.device) for k, v in batch_query.items()
                }
                embeddings_query = self.model(**batch_query)
            query_embeddings.extend(list(torch.unbind(embeddings_query.to("cpu"))))

        # Search
        results = []
        for query_emb in query_embeddings:
            query_emb = query_emb.float().cpu().numpy()
            try:
                search_results = self.retriever.search(query_emb, topk=topk)

                for score, doc_id in search_results:
                    image_path = self.image_paths.get(doc_id)
                    if image_path:
                        # Extract metadata from path
                        path_parts = Path(image_path).parts
                        filename = Path(image_path).name
                        pdf_name = path_parts[-2] if len(path_parts) > 1 else "unknown"

                        # Extract page number from filename
                        page_number = None
                        if filename.startswith("page_") and filename.endswith(".png"):
                            try:
                                page_number = int(
                                    filename.replace("page_", "").replace(".png", "")
                                )
                            except:
                                pass

                        results.append(
                            SearchResult(
                                image_path=image_path,
                                score=float(score),
                                doc_id=doc_id,
                                filename=filename,
                                page_number=page_number,
                                pdf_name=pdf_name,
                            )
                        )
            except Exception as e:
                logger.error(f"Search failed: {e}")
                return []

        # Sort by score and remove duplicates
        unique_results = {}
        for result in results:
            if (
                result.image_path not in unique_results
                or result.score > unique_results[result.image_path].score
            ):
                unique_results[result.image_path] = result

        final_results = sorted(
            unique_results.values(), key=lambda x: x.score, reverse=True
        )
        return final_results[:topk]

    def get_collection_info(self) -> CollectionInfo:
        """Get information about this collection"""
        return CollectionInfo(
            collection_name=self.collection_name,
            model_name=self.model_name,
            indexed_pdfs=len(self.indexed_pdfs),
            total_images=len(self.image_paths),
            created_at=self.created_at,
            last_updated=self.last_updated,
        )

    def close(self):
        """Clean up resources"""
        try:
            if hasattr(self, "client"):
                self.client.close()
        except Exception as e:
            logger.warning(f"Error during cleanup: {e}")


class ServiceManager:
    """Manages multiple PDFVisualSearchService instances"""

    def __init__(self):
        self.services: Dict[str, PDFVisualSearchService] = {}
        self.temp_dirs: Dict[str, str] = {}
        self.startup_time = time.time()

    def get_service_key(self, model_name: str, collection_name: str) -> str:
        """Generate a unique key for service identification"""
        return f"{model_name}_{collection_name}"

    def create_service(
        self, collection_name: str, model_name: str, force_reindex: bool = False
    ) -> PDFVisualSearchService:
        """Create or get existing service"""
        service_key = self.get_service_key(model_name, collection_name)

        if service_key in self.services and not force_reindex:
            return self.services[service_key]

        # Clean up existing service if force reindex
        if service_key in self.services:
            try:
                self.services[service_key].close()
                del self.services[service_key]
                MemoryManager.cleanup_memory()
            except Exception as e:
                logger.error(f"Error cleaning up existing service: {e}")

        # Create new service
        service = PDFVisualSearchService(
            collection_name=collection_name, model_name=model_name, reset_database=True
        )

        self.services[service_key] = service
        return service

    def get_service(
        self, model_name: str, collection_name: str
    ) -> Optional[PDFVisualSearchService]:
        """Get existing service"""
        service_key = self.get_service_key(model_name, collection_name)
        return self.services.get(service_key)

    def delete_service(self, model_name: str, collection_name: str) -> bool:
        """Delete service and cleanup resources"""
        service_key = self.get_service_key(model_name, collection_name)

        if service_key not in self.services:
            return False

        try:
            service = self.services[service_key]
            service.close()
            del self.services[service_key]

            # Clean up files
            safe_model_name = model_name.replace("/", "_").replace(".", "_")
            db_pattern = (
                f"{settings.milvus_db_prefix}{collection_name}_{safe_model_name}"
            )
            images_dir = f"{settings.images_dir_prefix}{collection_name}"

            # Remove database files
            for file_path in Path(".").glob(f"{db_pattern}*"):
                if file_path.is_file():
                    file_path.unlink()
                elif file_path.is_dir():
                    shutil.rmtree(file_path)

            # Remove images directory
            if os.path.exists(images_dir):
                shutil.rmtree(images_dir)

            MemoryManager.cleanup_memory()
            return True

        except Exception as e:
            logger.error(f"Error deleting service: {e}")
            return False

    def list_collections(self) -> List[CollectionInfo]:
        """List all active collections"""
        return [service.get_collection_info() for service in self.services.values()]

    def create_temp_dir(self) -> Tuple[str, str]:
        """Create a temporary directory and return its ID and path"""
        temp_id = str(uuid.uuid4())
        temp_dir = tempfile.mkdtemp(prefix=settings.temp_dir_prefix)
        self.temp_dirs[temp_id] = temp_dir
        return temp_id, temp_dir

    def cleanup_temp_dir(self, temp_id: str) -> bool:
        """Cleanup specific temporary directory"""
        if temp_id in self.temp_dirs:
            success = MemoryManager.cleanup_temp_directory(self.temp_dirs[temp_id])
            if success:
                del self.temp_dirs[temp_id]
            return success
        return False

    def cleanup_all_temp_dirs(self) -> int:
        """Cleanup all temporarydirectories"""
        cleaned_count = 0
        for temp_id in list(self.temp_dirs.keys()):
            if self.cleanup_temp_dir(temp_id):
                cleaned_count += 1
        return cleaned_count

    def get_uptime(self) -> float:
        """Get application uptime in seconds"""
        return time.time() - self.startup_time

    def cleanup_all(self):
        """Cleanup all resources"""
        # Close all services
        for service in self.services.values():
            try:
                service.close()
            except Exception as e:
                logger.error(f"Error closing service: {e}")

        self.services.clear()

        # Clean up temp directories
        self.cleanup_all_temp_dirs()

        # Force memory cleanup
        MemoryManager.cleanup_memory()
