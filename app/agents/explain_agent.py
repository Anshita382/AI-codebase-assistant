from typing import AsyncGenerator
from app.core.vector_store import get_vector_store
from app.services.llm import get_llm


EXPLAIN_PROMPT = """You are a senior engineer explaining code to a teammate.

Given a code file or snippet, provide:
1. **Purpose**: What this code does at a high level
2. **Key Components**: Important functions, classes, or patterns
3. **How It Works**: Step-by-step walkthrough of the logic
4. **Dependencies**: What it imports and why
5. **Potential Issues**: Any code smells, bugs, or improvements

Be clear and educational. Use the actual code to illustrate your points."""


async def explain_file(
    repo_id: str,
    file_path: str,
) -> AsyncGenerator[str, None]:
    """Explain a specific file from the codebase."""
    store = get_vector_store()

    # Search for chunks from this specific file
    results = store.search(
        query=f"file:{file_path}",
        repo_ids=[repo_id],
        top_k=10,
    )

    # Filter to just this file's chunks
    file_chunks = [r for r in results if r.file_path == file_path]
    if not file_chunks:
        # Broader search
        file_chunks = results[:5]

    code_content = "\n\n".join(
        f"```{r.chunk.language}\n{r.chunk.content}\n```"
        for r in file_chunks
    )

    messages = [
        {"role": "system", "content": EXPLAIN_PROMPT},
        {
            "role": "user",
            "content": f"Explain this file: **{file_path}**\n\n{code_content}",
        },
    ]

    llm = get_llm()
    async for token in llm.stream(messages):
        yield token


FIX_PROMPT = """You are a senior engineer reviewing code for bugs and improvements.

Given the code context and a description of the issue, provide:
1. **Root Cause**: What's causing the problem
2. **Fix**: Exact code changes needed (show before/after)
3. **Explanation**: Why this fix works
4. **Prevention**: How to prevent similar issues

Show concrete code, not vague advice."""


async def suggest_fix(
    question: str,
    repo_id: str,
) -> AsyncGenerator[str, None]:
    """Suggest fixes based on the codebase context."""
    store = get_vector_store()
    results = store.search(query=question, repo_ids=[repo_id], top_k=8)

    context_parts = []
    for r in results:
        context_parts.append(
            f"File: {r.file_path} (lines {r.chunk.start_line}-{r.chunk.end_line})\n"
            f"```{r.chunk.language}\n{r.chunk.content}\n```"
        )

    messages = [
        {"role": "system", "content": FIX_PROMPT},
        {
            "role": "user",
            "content": (
                f"## Relevant Code\n\n{'---'.join(context_parts)}\n\n"
                f"## Issue\n\n{question}"
            ),
        },
    ]

    llm = get_llm()
    async for token in llm.stream(messages):
        yield token
