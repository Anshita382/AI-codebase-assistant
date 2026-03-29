from pydantic import BaseModel, Field
from typing import Optional


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    repo_ids: Optional[list[str]] = None
    top_k: int = Field(default=5, ge=1, le=20)
    mode: str = Field(default="qa", pattern="^(qa|explain|fix|deps)$")
    file_path: Optional[str] = None


class QueryResponse(BaseModel):
    answer: str
    sources: list[dict] = []
    cached: bool = False


class RepoResponse(BaseModel):
    id: str
    name: str
    file_count: int
    chunk_count: int
    languages: list[str]
    status: str
    indexed_at: str


class GitHubUploadRequest(BaseModel):
    url: str = Field(..., pattern=r"^https?://github\.com/.+/.+$")
    branch: str = "main"


class EvalRequest(BaseModel):
    repo_id: str
    dataset_path: Optional[str] = None


class EvalResult(BaseModel):
    total: int
    correct: int
    accuracy: float
    results: list[dict]


class HealthResponse(BaseModel):
    status: str
    redis_connected: bool
    repos_count: int
    version: str = "1.0.0"
