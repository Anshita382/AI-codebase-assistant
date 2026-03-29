import os
import json
import pickle
import numpy as np
import faiss
from typing import Optional
from app.models import CodeChunk, QueryResult
from app.core.embedder import get_embedder
from app.config import get_settings


class VectorStore:
    """FAISS-backed vector store with per-repo indices."""

    def __init__(self):
        self.settings = get_settings()
        self.indices: dict[str, faiss.IndexFlatIP] = {}  # repo_id -> FAISS index
        self.chunks: dict[str, list[CodeChunk]] = {}     # repo_id -> chunk list
        self.embedder = get_embedder()

    def _store_path(self, repo_id: str) -> str:
        path = os.path.join(self.settings.repos_dir, repo_id)
        os.makedirs(path, exist_ok=True)
        return path

    def add_chunks(self, repo_id: str, chunks: list[CodeChunk], batch_size: int = 64):
        """Embed and index chunks for a repo."""
        if not chunks:
            return

        all_embeddings = []

        # Batch embedding
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            texts = [c.content for c in batch]
            embeddings = self.embedder.embed_texts(texts)
            all_embeddings.extend(embeddings)

        # Build FAISS index
        dim = len(all_embeddings[0])
        vectors = np.array(all_embeddings, dtype=np.float32)

        # Normalize for cosine similarity
        faiss.normalize_L2(vectors)

        index = faiss.IndexFlatIP(dim)  # Inner product = cosine after normalization
        index.add(vectors)

        self.indices[repo_id] = index
        self.chunks[repo_id] = chunks

        # Persist to disk
        self._save(repo_id)

    def search(
        self,
        query: str,
        repo_ids: Optional[list[str]] = None,
        top_k: int = 5,
    ) -> list[QueryResult]:
        """Search across one or more repos."""
        if repo_ids is None:
            repo_ids = list(self.indices.keys())

        # Embed query
        query_vec = np.array(
            self.embedder.embed_texts([query]), dtype=np.float32
        )
        faiss.normalize_L2(query_vec)

        all_results = []

        for repo_id in repo_ids:
            if repo_id not in self.indices:
                self._load(repo_id)
            if repo_id not in self.indices:
                continue

            index = self.indices[repo_id]
            chunks = self.chunks[repo_id]

            k = min(top_k, index.ntotal)
            if k == 0:
                continue

            scores, ids = index.search(query_vec, k)

            for score, idx in zip(scores[0], ids[0]):
                if idx < 0 or idx >= len(chunks):
                    continue
                chunk = chunks[idx]
                preview = chunk.content[:300].replace("\n", " ")
                all_results.append(QueryResult(
                    chunk=chunk,
                    score=float(score),
                    file_path=chunk.file_path,
                    preview=preview,
                ))

        # Sort by score descending, take top_k
        all_results.sort(key=lambda r: r.score, reverse=True)
        return all_results[:top_k]

    def delete_repo(self, repo_id: str):
        """Remove a repo's index."""
        self.indices.pop(repo_id, None)
        self.chunks.pop(repo_id, None)

        store_path = self._store_path(repo_id)
        for fname in ["index.faiss", "chunks.pkl"]:
            fpath = os.path.join(store_path, fname)
            if os.path.exists(fpath):
                os.remove(fpath)

    def _save(self, repo_id: str):
        store = self._store_path(repo_id)
        faiss.write_index(self.indices[repo_id], os.path.join(store, "index.faiss"))
        with open(os.path.join(store, "chunks.pkl"), "wb") as f:
            pickle.dump(self.chunks[repo_id], f)

    def _load(self, repo_id: str):
        store = self._store_path(repo_id)
        idx_path = os.path.join(store, "index.faiss")
        chunks_path = os.path.join(store, "chunks.pkl")

        if os.path.exists(idx_path) and os.path.exists(chunks_path):
            self.indices[repo_id] = faiss.read_index(idx_path)
            with open(chunks_path, "rb") as f:
                self.chunks[repo_id] = pickle.load(f)

    def get_stats(self, repo_id: str) -> dict:
        if repo_id not in self.indices:
            self._load(repo_id)
        if repo_id not in self.indices:
            return {"vectors": 0, "chunks": 0}
        return {
            "vectors": self.indices[repo_id].ntotal,
            "chunks": len(self.chunks.get(repo_id, [])),
        }


# Singleton
_store = None


def get_vector_store() -> VectorStore:
    global _store
    if _store is None:
        _store = VectorStore()
    return _store
