import hashlib
import json
import numpy as np
from openai import OpenAI
import httpx
from app.config import get_settings


class Embedder:
    def __init__(self):
        self.settings = get_settings()
        self._dimension = None

        if self.settings.llm_provider == "openai":
            self.client = OpenAI(api_key=self.settings.openai_api_key)
        else:
            self.client = None

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            # Get dimension by embedding a test string
            test = self.embed_texts(["test"])
            self._dimension = len(test[0])
        return self._dimension

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts."""
        if not texts:
            return []

        if self.settings.llm_provider == "openai":
            return self._embed_openai(texts)
        else:
            return self._embed_local(texts)

    def _embed_openai(self, texts: list[str]) -> list[list[float]]:
        """Use OpenAI embeddings API."""
        # Truncate very long texts
        truncated = [t[:8000] for t in texts]

        response = self.client.embeddings.create(
            model=self.settings.embedding_model,
            input=truncated,
        )
        return [item.embedding for item in response.data]

    def _embed_local(self, texts: list[str]) -> list[list[float]]:
        """Use local Ollama embeddings."""
        embeddings = []
        for text in texts:
            resp = httpx.post(
                f"{self.settings.local_llm_url}/api/embeddings",
                json={"model": self.settings.embedding_model, "prompt": text[:8000]},
                timeout=30.0,
            )
            resp.raise_for_status()
            embeddings.append(resp.json()["embedding"])
        return embeddings

    def text_hash(self, text: str) -> str:
        """Create a hash for cache key."""
        return hashlib.md5(text.encode()).hexdigest()


# Singleton
_embedder = None


def get_embedder() -> Embedder:
    global _embedder
    if _embedder is None:
        _embedder = Embedder()
    return _embedder
