from dataclasses import dataclass, field
from typing import Optional
from datetime import datetime
import uuid


@dataclass
class CodeChunk:
    id: str
    repo_id: str
    file_path: str
    content: str
    language: str
    start_line: int
    end_line: int
    chunk_type: str = "code"  # "code", "docstring", "comment"
    embedding: Optional[list] = None

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "repo_id": self.repo_id,
            "file_path": self.file_path,
            "content": self.content,
            "language": self.language,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "chunk_type": self.chunk_type,
        }


@dataclass
class RepoInfo:
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    name: str = ""
    path: str = ""
    file_count: int = 0
    chunk_count: int = 0
    indexed_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    languages: list = field(default_factory=list)
    status: str = "pending"  # "pending", "indexing", "ready", "error"

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "path": self.path,
            "file_count": self.file_count,
            "chunk_count": self.chunk_count,
            "indexed_at": self.indexed_at,
            "languages": self.languages,
            "status": self.status,
        }


@dataclass
class QueryResult:
    chunk: CodeChunk
    score: float
    file_path: str
    preview: str


SUPPORTED_EXTENSIONS = {
    ".py": "python",
    ".js": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".jsx": "javascript",
    ".java": "java",
    ".go": "go",
    ".rs": "rust",
    ".rb": "ruby",
    ".php": "php",
    ".c": "c",
    ".cpp": "cpp",
    ".h": "c",
    ".hpp": "cpp",
    ".cs": "csharp",
    ".swift": "swift",
    ".kt": "kotlin",
    ".scala": "scala",
    ".r": "r",
    ".sql": "sql",
    ".sh": "bash",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".json": "json",
    ".toml": "toml",
    ".xml": "xml",
    ".md": "markdown",
    ".txt": "text",
    ".dockerfile": "dockerfile",
    ".tf": "terraform",
    ".vue": "vue",
    ".svelte": "svelte",
}

SKIP_DIRS = {
    "node_modules", ".git", "__pycache__", ".venv", "venv",
    "dist", "build", ".next", ".nuxt", "target", "vendor",
    ".idea", ".vscode", "coverage", ".tox", "egg-info",
}
