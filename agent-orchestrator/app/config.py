import os
from typing import Optional

from app.rag.relevance import validate_relevance_threshold

try:
    from pydantic_settings import BaseSettings, SettingsConfigDict
    from pydantic import Field, field_validator

    class Settings(BaseSettings):
        app_name: str = "CardioAgent-Ops - Agent Orchestrator"
        environment: str = "production"
        
        # Microservice URLs
        llm_server_url: str = "http://localhost:11434"
        vector_db_url: str = "http://localhost:6333"
        audio_engine_url: str = "http://audio-engine:8000/predict"
        mlflow_tracking_uri: str = "http://mlflow-server:5000"
        
        # Execution settings
        llm_model: str = "llama3.2:3b"
        collection_name: str = "esc_guidelines"
        embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
        embedding_model_revision: str = "main"
        vector_dimension: int = 384
        rag_min_relevance_score: Optional[float] = Field(
            default=None,
            description=(
                "Optional calibrated COSINE cutoff. When absent, non-empty "
                "retrievals fail closed as insufficiently relevant."
            ),
        )
        mock_mode: bool = False
        max_retries: int = 2
        timeout_seconds: float = 120.0

        # Langfuse Tracing settings
        langfuse_public_key: str = ""
        langfuse_secret_key: str = ""
        langfuse_host: str = "https://cloud.langfuse.com"
        enable_tracing: bool = False

        model_config = SettingsConfigDict(
            env_file=".env",
            env_file_encoding="utf-8",
            extra="ignore"
        )

        @field_validator("rag_min_relevance_score")
        @classmethod
        def validate_rag_min_relevance_score(
            cls,
            value: Optional[float],
        ) -> Optional[float]:
            return validate_relevance_threshold(value)

    settings = Settings()

except ImportError:
    class Settings:
        def __init__(self):
            self.app_name = os.getenv("APP_NAME", "CardioAgent-Ops - Agent Orchestrator")
            self.environment = os.getenv("ENVIRONMENT", "production")
            self.llm_server_url = os.getenv("LLM_SERVER_URL", "http://localhost:11434")
            self.vector_db_url = os.getenv("VECTOR_DB_URL", "http://localhost:6333")
            self.audio_engine_url = os.getenv("AUDIO_ENGINE_URL", "http://audio-engine:8000/predict")
            self.mlflow_tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow-server:5000")
            self.llm_model = os.getenv("LLM_MODEL", "llama3.2:3b")
            self.collection_name = os.getenv("COLLECTION_NAME", "esc_guidelines")
            self.embedding_model_name = os.getenv(
                "EMBEDDING_MODEL_NAME",
                "sentence-transformers/all-MiniLM-L6-v2"
            )
            self.embedding_model_revision = os.getenv(
                "EMBEDDING_MODEL_REVISION",
                "main",
            )
            self.vector_dimension = int(os.getenv("VECTOR_DIMENSION", "384"))
            raw_relevance_score = os.getenv("RAG_MIN_RELEVANCE_SCORE")
            try:
                relevance_score = (
                    float(raw_relevance_score)
                    if raw_relevance_score is not None
                    else None
                )
            except ValueError as exc:
                raise ValueError(
                    "RAG_MIN_RELEVANCE_SCORE must be a finite COSINE score"
                ) from exc
            self.rag_min_relevance_score = validate_relevance_threshold(
                relevance_score
            )
            self.mock_mode = os.getenv("MOCK_MODE", "false").lower() in ("true", "1")
            self.max_retries = int(os.getenv("MAX_RETRIES", "2"))
            self.timeout_seconds = float(os.getenv("TIMEOUT_SECONDS", "120.0"))
            
            # Langfuse settings
            self.langfuse_public_key = os.getenv("LANGFUSE_PUBLIC_KEY", "")
            self.langfuse_secret_key = os.getenv("LANGFUSE_SECRET_KEY", "")
            self.langfuse_host = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")
            self.enable_tracing = os.getenv("ENABLE_TRACING", "false").lower() in ("true", "1")

    settings = Settings()
