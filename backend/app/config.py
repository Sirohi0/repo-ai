from pydantic_settings import BaseSettings
from pydantic import Field
from functools import lru_cache
from pathlib import Path


class Settings(BaseSettings):
    """
    Central config for Repo AI.
    All values are loaded from the .env file.
    Access anywhere via: from app.config import get_settings; settings = get_settings()
    """

    # ── App ───────────────────────────────────
    app_name: str       = Field(default="Repo AI")
    app_env: str        = Field(default="development")
    app_port: int       = Field(default=8000)
    debug: bool         = Field(default=True)

    # ── Auth ──────────────────────────────────
    api_secret_key: str = Field(default="changeme_use_a_long_random_string")

    # ── LLM ───────────────────────────────────
    llm_provider: str   = Field(default="openai")       # openai | anthropic
    llm_model: str      = Field(default="gpt-4o")
    openai_api_key: str = Field(default="")
    anthropic_api_key: str = Field(default="")
    groq_api_key: str = Field(default="", env="GROQ_API_KEY")

    # ── Embeddings ────────────────────────────
    embedding_model: str = Field(default="all-MiniLM-L6-v2")

    # ── Storage ───────────────────────────────
    chroma_db_path: str = Field(default="./data/embeddings")
    repos_path: str     = Field(default="./data/repos")

    # ── GitHub ────────────────────────────────
    github_token: str   = Field(default="")

    # ── Redis ─────────────────────────────────
    redis_url: str      = Field(default="redis://localhost:6379/0")

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"

    # ── Derived helpers ───────────────────────
    @property
    def repos_dir(self) -> Path:
        path = Path(self.repos_path)
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def chroma_dir(self) -> Path:
        path = Path(self.chroma_db_path)
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def is_production(self) -> bool:
        return self.app_env == "production"


@lru_cache()
def get_settings() -> Settings:
    """
    Returns a cached Settings instance.
    Use this everywhere instead of instantiating Settings() directly.
    """
    return Settings()