import os
import tempfile
import pytest
from app.core.parser import walk_repo, extract_imports, extract_functions, get_file_summary
from app.core.chunker import chunk_code


class TestParser:
    def test_extract_python_imports(self):
        code = "import os\nfrom pathlib import Path\nimport json\nfrom app.models import User"
        imports = extract_imports(code, "python")
        assert "os" in imports
        assert "pathlib" in imports
        assert "app.models" in imports

    def test_extract_js_imports(self):
        code = """import React from 'react';\nconst fs = require('fs');\nimport { useState } from 'react';"""
        imports = extract_imports(code, "javascript")
        assert "react" in imports
        assert "fs" in imports

    def test_extract_python_functions(self):
        code = "def hello():\n    pass\n\nasync def fetch_data(url: str):\n    pass\n\nclass Foo:\n    def bar(self):\n        pass"
        funcs = extract_functions(code, "python")
        names = [f["name"] for f in funcs]
        assert "hello" in names
        assert "fetch_data" in names
        assert "bar" in names

    def test_extract_js_functions(self):
        code = "function greet(name) {}\nexport async function fetchUser(id) {}\nconst add = (a, b) => a + b;"
        funcs = extract_functions(code, "javascript")
        names = [f["name"] for f in funcs]
        assert "greet" in names
        assert "fetchUser" in names
        assert "add" in names

    def test_walk_repo(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create test files
            with open(os.path.join(tmpdir, "main.py"), "w") as f:
                f.write("print('hello')")
            with open(os.path.join(tmpdir, "data.json"), "w") as f:
                f.write('{"key": "value"}')
            with open(os.path.join(tmpdir, "image.png"), "wb") as f:
                f.write(b"\x89PNG")

            # node_modules should be skipped
            os.makedirs(os.path.join(tmpdir, "node_modules"))
            with open(os.path.join(tmpdir, "node_modules", "pkg.js"), "w") as f:
                f.write("module.exports = {}")

            files = list(walk_repo(tmpdir))
            paths = [f[0] for f in files]
            assert "main.py" in paths
            assert "data.json" in paths
            assert "image.png" not in paths  # Not a supported extension
            # node_modules should be skipped
            assert not any("node_modules" in p for p in paths)

    def test_file_summary(self):
        code = "import os\n\ndef main():\n    pass\n"
        summary = get_file_summary("test.py", code, "python")
        assert "test.py" in summary
        assert "python" in summary
        assert "main" in summary


class TestChunker:
    def test_basic_chunking(self):
        content = "\n".join([f"line {i}" for i in range(100)])
        chunks = chunk_code("test.py", content, "python", "repo1", chunk_size=200, chunk_overlap=50)
        assert len(chunks) > 1

        # First chunk should have file summary
        assert chunks[0].content.startswith("[")

        # All chunks should have correct metadata
        for chunk in chunks:
            assert chunk.repo_id == "repo1"
            assert chunk.file_path == "test.py"
            assert chunk.language == "python"

    def test_small_file_single_chunk(self):
        content = "def hello():\n    return 'world'"
        chunks = chunk_code("small.py", content, "python", "repo1", chunk_size=1000)
        assert len(chunks) == 1

    def test_overlap_exists(self):
        content = "\n".join([f"unique_line_{i}_content" for i in range(50)])
        chunks = chunk_code("test.py", content, "python", "repo1", chunk_size=200, chunk_overlap=80)

        if len(chunks) >= 2:
            # Check that consecutive chunks share some content
            c1_lines = set(chunks[0].content.split("\n"))
            c2_lines = set(chunks[1].content.split("\n"))
            overlap = c1_lines & c2_lines
            # Some overlap should exist (excluding the file summary line)
            assert len(overlap) >= 1
