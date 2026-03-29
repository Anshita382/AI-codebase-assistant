import os
import json
import shutil
import zipfile
import tempfile
from typing import Optional
from app.models import RepoInfo, CodeChunk
from app.core.parser import walk_repo, extract_imports
from app.core.chunker import chunk_code
from app.core.vector_store import get_vector_store
from app.config import get_settings


class RepoManager:
    """Manages repo lifecycle: upload → parse → chunk → index."""

    def __init__(self):
        self.settings = get_settings()
        self.repos: dict[str, RepoInfo] = {}
        self._meta_path = os.path.join(self.settings.repos_dir, "repos_meta.json")
        os.makedirs(self.settings.repos_dir, exist_ok=True)
        self._load_meta()

    def _load_meta(self):
        if os.path.exists(self._meta_path):
            with open(self._meta_path) as f:
                data = json.load(f)
            for item in data:
                repo = RepoInfo(**item)
                self.repos[repo.id] = repo

    def _save_meta(self):
        data = [r.to_dict() for r in self.repos.values()]
        with open(self._meta_path, "w") as f:
            json.dump(data, f, indent=2)

    async def upload_zip(self, file_content: bytes, filename: str) -> RepoInfo:
        """Process an uploaded zip file."""
        repo = RepoInfo(name=filename.replace(".zip", ""))
        repo.status = "indexing"
        self.repos[repo.id] = repo
        self._save_meta()

        # Extract zip
        repo_dir = os.path.join(self.settings.repos_dir, repo.id, "source")
        os.makedirs(repo_dir, exist_ok=True)

        with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tmp:
            tmp.write(file_content)
            tmp_path = tmp.name

        try:
            with zipfile.ZipFile(tmp_path, "r") as zf:
                zf.extractall(repo_dir)
        finally:
            os.unlink(tmp_path)

        # Check if zip had a single root directory
        entries = os.listdir(repo_dir)
        if len(entries) == 1 and os.path.isdir(os.path.join(repo_dir, entries[0])):
            repo_dir = os.path.join(repo_dir, entries[0])

        repo.path = repo_dir
        await self._index_repo(repo)
        return repo

    async def upload_directory(self, dir_path: str, name: str) -> RepoInfo:
        """Index a local directory."""
        repo = RepoInfo(name=name)
        repo.path = os.path.abspath(dir_path)
        repo.status = "indexing"
        self.repos[repo.id] = repo
        self._save_meta()

        await self._index_repo(repo)
        return repo

    async def _index_repo(self, repo: RepoInfo):
        """Parse, chunk, and embed all files in a repo."""
        try:
            all_chunks: list[CodeChunk] = []
            languages = set()
            file_count = 0

            for file_path, content, language in walk_repo(repo.path):
                file_count += 1
                languages.add(language)

                chunks = chunk_code(
                    file_path=file_path,
                    content=content,
                    language=language,
                    repo_id=repo.id,
                    chunk_size=self.settings.chunk_size,
                    chunk_overlap=self.settings.chunk_overlap,
                )
                all_chunks.extend(chunks)

            # Build vector index
            store = get_vector_store()
            store.add_chunks(repo.id, all_chunks)

            repo.file_count = file_count
            repo.chunk_count = len(all_chunks)
            repo.languages = list(languages)
            repo.status = "ready"

        except Exception as e:
            repo.status = "error"
            raise e
        finally:
            self._save_meta()

    def get_repo(self, repo_id: str) -> Optional[RepoInfo]:
        return self.repos.get(repo_id)

    def list_repos(self) -> list[RepoInfo]:
        return list(self.repos.values())

    def delete_repo(self, repo_id: str) -> bool:
        if repo_id not in self.repos:
            return False

        # Delete vector index
        store = get_vector_store()
        store.delete_repo(repo_id)

        # Delete files
        repo_dir = os.path.join(self.settings.repos_dir, repo_id)
        if os.path.exists(repo_dir):
            shutil.rmtree(repo_dir)

        del self.repos[repo_id]
        self._save_meta()
        return True

    def get_files(self, repo_id: str) -> list[dict]:
        """List all indexed files in a repo."""
        repo = self.repos.get(repo_id)
        if not repo or not repo.path:
            return []

        files = []
        for file_path, content, language in walk_repo(repo.path):
            lines = len(content.split("\n"))
            files.append({
                "path": file_path,
                "language": language,
                "lines": lines,
                "size": len(content),
            })
        return files

    def get_dependencies(self, repo_id: str) -> dict:
        """Build dependency graph for a repo."""
        repo = self.repos.get(repo_id)
        if not repo or not repo.path:
            return {"nodes": [], "edges": []}

        nodes = []
        edges = []

        for file_path, content, language in walk_repo(repo.path):
            nodes.append({"id": file_path, "language": language})
            imports = extract_imports(content, language)
            for imp in imports:
                edges.append({"from": file_path, "to": imp})

        return {"nodes": nodes, "edges": edges}


# Singleton
_manager = None


def get_repo_manager() -> RepoManager:
    global _manager
    if _manager is None:
        _manager = RepoManager()
    return _manager
