from pydantic_settings import BaseSettings
from typing import List


class Settings(BaseSettings):
    # API Settings
    app_name: str = "PDF Visual Search API"
    app_version: str = "1.0.0"
    debug: bool = False

    # Server Settings
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 1
    timeout_keep_alive: int = 300

    # Model Settings
    supported_models: List[str] = ["vidore/colpali-v1.2", "vidore/colqwen2.5-v0.1"]
    default_model: str = "vidore/colpali-v1.2"
    device: str = "cuda"

    # Storage Settings
    temp_dir_prefix: str = "pdf_search_"
    max_upload_size: int = 100 * 1024 * 1024  # 100MB
    max_files_per_request: int = 10

    # Search Settings
    default_topk: int = 5
    max_topk: int = 50

    # Memory Management
    cleanup_interval: int = 3600  # 1 hour
    max_temp_dirs: int = 10

    # Database Settings
    milvus_db_prefix: str = "./milvus_"
    images_dir_prefix: str = "./images_"

    # Logging
    log_level: str = "INFO"
    log_format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


# Global settings instance
settings = Settings()
