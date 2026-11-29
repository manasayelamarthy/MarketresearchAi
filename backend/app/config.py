"""
Application configuration using Pydantic Settings.
Provides type-safe, validated configuration from environment variables.
"""
from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=[".env", "backend/.env"],
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ============================================================
    # LLM Configuration
    # ============================================================
    llm_provider: str = Field(default="freellmapi", validation_alias=AliasChoices("LLM_PROVIDER", "PROVIDER"))
    llm_model: str = Field(default="nemotron-3-ultra", validation_alias=AliasChoices("LLM_MODEL", "MODEL"))
    llm_base_url: str = Field(default="http://localhost:8000/v1", validation_alias=AliasChoices("LLM_BASE_URL", "BASE_URL"))
    llm_api_key: str = Field(default="", validation_alias=AliasChoices("LLM_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY", "API_KEY"))
    llm_temperature: float = Field(default=0.1, alias="LLM_TEMPERATURE", ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=4096, alias="LLM_MAX_TOKENS", gt=0)

    # ============================================================
    # Database Configuration
    # ============================================================
    database_url: str = Field(
        default="sqlite+aiosqlite:///./market_research.db",
        alias="DATABASE_URL"
    )
    database_echo: bool = Field(default=False, alias="DATABASE_ECHO")

    # ============================================================
    # Vector Store / RAG Configuration
    # ============================================================
    vector_store_path: str = Field(default="./data/vector_store", alias="VECTOR_STORE_PATH")
    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        alias="EMBEDDING_MODEL"
    )
    embedding_dimensions: int = Field(default=384, alias="EMBEDDING_DIMENSIONS", gt=0)

    # ============================================================
    # API Configuration
    # ============================================================
    api_host: str = Field(default="0.0.0.0", validation_alias=AliasChoices("API_HOST", "HOST"))
    api_port: int = Field(default=8000, validation_alias=AliasChoices("API_PORT", "PORT"), gt=0, le=65535)
    api_workers: int = Field(default=1, alias="API_WORKERS", gt=0)
    api_reload: bool = Field(default=True, alias="API_RELOAD")

    # ============================================================
    # Security Configuration
    # ============================================================
    secret_key: str = Field(default="", alias="SECRET_KEY")
    access_token_expire_minutes: int = Field(
        default=30,
        alias="ACCESS_TOKEN_EXPIRE_MINUTES",
        gt=0
    )
    rate_limit_requests: int = Field(
        default=100,
        alias="RATE_LIMIT_REQUESTS",
        gt=0
    )
    rate_limit_window: int = Field(
        default=60,
        alias="RATE_LIMIT_WINDOW",
        gt=0
    )

    # ============================================================
    # Logging Configuration
    # ============================================================
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    log_format: str = Field(default="json", alias="LOG_FORMAT")

    # ============================================================
    # External APIs (Optional)
    # ============================================================
    web_search_api_key: Optional[str] = Field(default=None, alias="WEB_SEARCH_API_KEY")
    financial_data_api_key: Optional[str] = Field(default=None, alias="FINANCIAL_DATA_API_KEY")

    # ============================================================
    # Cache (Optional Redis)
    # ============================================================
    redis_url: Optional[str] = Field(default=None, alias="REDIS_URL")

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        valid_levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        upper = v.upper()
        if upper not in valid_levels:
            raise ValueError(f"LOG_LEVEL must be one of {valid_levels}")
        return upper

    @field_validator("log_format")
    @classmethod
    def validate_log_format(cls, v: str) -> str:
        valid_formats = {"json", "console"}
        lower = v.lower()
        if lower not in valid_formats:
            raise ValueError(f"LOG_FORMAT must be one of {valid_formats}")
        return lower

    @field_validator("secret_key")
    @classmethod
    def validate_secret_key(cls, v: str) -> str:
        if not v or v == "your-secret-key-change-in-production":
            # Allow empty in development, but warn
            import warnings
            warnings.warn(
                "SECRET_KEY is not set or using default. "
                "Set a strong secret key in production!",
                UserWarning,
                stacklevel=2
            )
        return v

    @property
    def is_production(self) -> bool:
        """Check if running in production mode."""
        return not self.api_reload and self.log_level == "INFO"

    @property
    def vector_store_path_obj(self) -> Path:
        """Get vector store path as Path object."""
        path = Path(self.vector_store_path)
        path.mkdir(parents=True, exist_ok=True)
        return path


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Get cached settings instance.
    Using lru_cache ensures settings are loaded once and reused.
    """
    return Settings()


# Convenience function for dependency injection
def get_settings_dep() -> Settings:
    """FastAPI dependency for settings."""
    return get_settings()