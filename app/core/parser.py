import os
import re
from typing import Generator
from app.models import SUPPORTED_EXTENSIONS, SKIP_DIRS


def walk_repo(repo_path: str) -> Generator[tuple[str, str, str], None, None]:
    """Walk a repo directory and yield (file_path, content, language) tuples."""
    for root, dirs, files in os.walk(repo_path):
        # Skip unwanted directories
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]

        for fname in files:
            ext = os.path.splitext(fname)[1].lower()
            if ext not in SUPPORTED_EXTENSIONS:
                continue

            fpath = os.path.join(root, fname)
            rel_path = os.path.relpath(fpath, repo_path)

            # Skip very large files (>500KB)
            if os.path.getsize(fpath) > 500_000:
                continue

            try:
                with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
            except (OSError, PermissionError):
                continue

            if not content.strip():
                continue

            lang = SUPPORTED_EXTENSIONS[ext]
            yield rel_path, content, lang


def extract_imports(content: str, language: str) -> list[str]:
    """Extract import statements from source code."""
    imports = []

    if language == "python":
        for m in re.finditer(r"^from\s+([\w.]+)\s+import\s+.+", content, re.MULTILINE):
            imports.append(m.group(1))
        for m in re.finditer(r"^import\s+([\w.]+)", content, re.MULTILINE):
            imports.append(m.group(1))

    elif language in ("javascript", "typescript"):
        for m in re.finditer(r"""(?:import\s+.*?from\s+['"](.+?)['"]|require\(['"](.+?)['"]\))""", content):
            imports.append(m.group(1) or m.group(2))

    elif language == "go":
        for m in re.finditer(r'"([\w./]+)"', content):
            imports.append(m.group(1))

    elif language == "java":
        for m in re.finditer(r"^import\s+([\w.]+);", content, re.MULTILINE):
            imports.append(m.group(1))

    elif language == "rust":
        for m in re.finditer(r"^use\s+([\w:]+)", content, re.MULTILINE):
            imports.append(m.group(1))

    return imports


def extract_functions(content: str, language: str) -> list[dict]:
    """Extract function/method signatures."""
    functions = []

    if language == "python":
        for m in re.finditer(r"^(\s*)(?:async\s+)?def\s+(\w+)\s*\(([^)]*)\)", content, re.MULTILINE):
            indent = len(m.group(1))
            functions.append({
                "name": m.group(2),
                "params": m.group(3).strip(),
                "line": content[:m.start()].count("\n") + 1,
                "is_method": indent > 0,
            })

    elif language in ("javascript", "typescript"):
        for m in re.finditer(
            r"(?:export\s+)?(?:async\s+)?function\s+(\w+)\s*\(([^)]*)\)|"
            r"(?:const|let|var)\s+(\w+)\s*=\s*(?:async\s+)?\(?([^)]*)\)?\s*=>",
            content, re.MULTILINE
        ):
            name = m.group(1) or m.group(3)
            params = m.group(2) or m.group(4) or ""
            functions.append({
                "name": name,
                "params": params.strip(),
                "line": content[:m.start()].count("\n") + 1,
            })

    return functions


def get_file_summary(file_path: str, content: str, language: str) -> str:
    """Create a summary header for a file chunk."""
    lines = content.split("\n")
    line_count = len(lines)
    funcs = extract_functions(content, language)
    imports = extract_imports(content, language)

    summary = f"File: {file_path} | Language: {language} | Lines: {line_count}"
    if funcs:
        func_names = [f["name"] for f in funcs[:10]]
        summary += f" | Functions: {', '.join(func_names)}"
    if imports:
        summary += f" | Imports: {', '.join(imports[:10])}"

    return summary
