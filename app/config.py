 
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Enterprise Knowledge Assistant"
    app_version: str = "0.1.0"
    environment: str = "development"

    database_url: str = "postgresql://postgres:password@localhost:5432/knowledge_db"
    redis_url: str = "redis://localhost:6379/0"
    cache_enabled: bool = True
    embedding_cache_ttl: int = 86400
    retrieval_cache_ttl: int = 1800
    answer_cache_ttl: int = 900
    prompt_version: str = "v1"

    groq_api_key: str = ""
    groq_model: str = "llama-3.1-8b-instant"
    llm_timeout_seconds: float = 30.0
    llm_max_retries: int = 2

    api_auth_enabled: bool = False
    api_keys: str = ""
    rate_limit_enabled: bool = False
    rate_limit_rpm: int = 60
    log_level: str = "INFO"

    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = ""

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    index_dir: str = "data/indexes"

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore"
    )


settings = Settings()
