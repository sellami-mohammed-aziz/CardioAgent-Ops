import os
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    app_name: str = "CardioAgent-Ops - Vector DB Service"
    environment: str = "production"
    
    # Qdrant settings
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_api_key: str = ""
    collection_name: str = "esc_guidelines"
    
    # Embedding settings
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_model_revision: str = "main"
    vector_dimension: int = 384
    
    # Defaults
    data_path: str = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "esc_guidelines.json")
    default_top_k: int = 5

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

settings = Settings()
