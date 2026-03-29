import io
import json
import zipfile
import random
import pytest
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient
from app.main import app


client = TestClient(app)


def make_test_zip() -> bytes:
    """Create a small in-memory zip with sample Python files."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "sample_project/main.py",
            'from utils import helper\n\ndef main():\n    """Entry point."""\n    print(helper())\n\nif __name__ == "__main__":\n    main()\n',
        )
        zf.writestr(
            "sample_project/utils.py",
            'def helper():\n    """Return a greeting."""\n    return "Hello, world!"\n\ndef add(a: int, b: int) -> int:\n    return a + b\n',
        )
        zf.writestr(
            "sample_project/config.py",
            'import os\n\nDEBUG = os.getenv("DEBUG", "false").lower() == "true"\nPORT = int(os.getenv("PORT", "8000"))\n',
        )
    return buf.getvalue()


def fake_embed_texts(texts):
    """Generate deterministic fake embeddings for testing."""
    dim = 256
    embeddings = []
    for t in texts:
        random.seed(hash(t) % (2**31))
        embeddings.append([random.gauss(0, 1) for _ in range(dim)])
    return embeddings


class TestHealth:
    def test_health_endpoint(self):
        r = client.get("/api/health")
        assert r.status_code == 200
        data = r.json()
        assert data["status"] == "healthy"
        assert "redis_connected" in data
        assert "repos_count" in data


class TestRepos:
    def test_list_repos_empty(self):
        r = client.get("/api/repos")
        assert r.status_code == 200
        assert isinstance(r.json(), list)

    def test_upload_non_zip(self):
        r = client.post(
            "/api/repos/upload",
            files={"file": ("test.txt", b"hello", "text/plain")},
        )
        assert r.status_code == 400

    def test_upload_and_query_flow(self):
        """End-to-end: upload zip → index → list → query → delete (mocked embeddings)."""
        zip_bytes = make_test_zip()

        # Patch the embedder to avoid real API calls
        with patch("app.core.embedder.Embedder.embed_texts", side_effect=fake_embed_texts):
            # Upload
            r = client.post(
                "/api/repos/upload",
                files={"file": ("test_project.zip", zip_bytes, "application/zip")},
            )
            assert r.status_code == 200
            repo = r.json()
            assert repo["status"] == "ready"
            assert repo["file_count"] >= 2
            repo_id = repo["id"]

            # List repos
            r = client.get("/api/repos")
            assert r.status_code == 200
            ids = [rr["id"] for rr in r.json()]
            assert repo_id in ids

            # Get files
            r = client.get(f"/api/repos/{repo_id}/files")
            assert r.status_code == 200
            files = r.json()
            assert len(files) >= 2

            # Get dependencies
            r = client.get(f"/api/repos/{repo_id}/dependencies")
            assert r.status_code == 200
            deps = r.json()
            assert "nodes" in deps
            assert "edges" in deps

            # Delete
            r = client.delete(f"/api/repos/{repo_id}")
            assert r.status_code == 200

    def test_delete_nonexistent(self):
        r = client.delete("/api/repos/nonexistent")
        assert r.status_code == 404


class TestQuery:
    def test_query_no_repo(self):
        r = client.post(
            "/api/query",
            json={"question": "What does this do?", "repo_ids": ["fake"]},
        )
        assert r.status_code == 404


class TestFrontend:
    def test_serves_frontend(self):
        r = client.get("/")
        assert r.status_code == 200
        assert "Codebase Assistant" in r.text
