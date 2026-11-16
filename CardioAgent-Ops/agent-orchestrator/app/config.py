import os

try:
    from pydantic_settings import BaseSettings, SettingsConfigDict

    class Settings(BaseSettings):
        app_name: str = "CardioAgent-Ops - Agent Orchestrator"
        environment: str = "production"
        
        # Microservice URLs
        llm_server_url: str = "http://llm-server:11434"
        llm_model: str = "cardio-llm"
        vector_db_url: str = "http://vector-db:8000"
        
        # Execution settings
        mock_mode: bool = False
        max_retries: int = 2
        timeout_seconds: float = 10.0

        # Langfuse Tracing settings
        langfuse_public_key: str = "pk-lf-mock-key"
        langfuse_secret_key: str = "sk-lf-mock-key"
        langfuse_host: str = "https://cloud.langfuse.com"
        enable_tracing: bool = True

        model_config = SettingsConfigDict(
            env_file=".env",
            env_file_encoding="utf-8",
            extra="ignore"
        )

    settings = Settings()

except ImportError:
    class Settings:
        def __init__(self):
            self.app_name = os.getenv("APP_NAME", "CardioAgent-Ops - Agent Orchestrator")
            self.environment = os.getenv("ENVIRONMENT", "production")
            self.llm_server_url = os.getenv("LLM_SERVER_URL", "http://llm-server:11434")
            self.llm_model = os.getenv("LLM_MODEL", "cardio-llm")
            self.vector_db_url = os.getenv("VECTOR_DB_URL", "http://vector-db:8000")
            self.mock_mode = os.getenv("MOCK_MODE", "false").lower() in ("true", "1")
            self.max_retries = int(os.getenv("MAX_RETRIES", "2"))
            self.timeout_seconds = float(os.getenv("TIMEOUT_SECONDS", "10.0"))
            
            # Langfuse settings
            self.langfuse_public_key = os.getenv("LANGFUSE_PUBLIC_KEY", "pk-lf-mock-key")
            self.langfuse_secret_key = os.getenv("LANGFUSE_SECRET_KEY", "sk-lf-mock-key")
            self.langfuse_host = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")
            self.enable_tracing = os.getenv("ENABLE_TRACING", "true").lower() in ("true", "1")

    settings = Settings()
