from pydantic_settings import BaseSettings
from functools import lru_cache
import os


class Settings(BaseSettings):
    # LLM
    openai_api_key: str = ""
    llm_provider: str = "openai"  # "openai" or "local"
    llm_model: str = "gpt-4o-mini"
    local_llm_url: str = "http://localhost:11434"
    embedding_model: str = "text-embedding-3-small"

    # Redis
    redis_url: str = "redis://localhost:6379"

    # RAG
    chunk_size: int = 1000
    chunk_overlap: int = 200
    top_k: int = 5

    # Storage
    repos_dir: str = "./repos_data"

    class Config:
        env_file = ".env"
        extra = "ignore"


@lru_cache()
def get_settings() -> Settings:
    return Settings()
