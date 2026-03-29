from typing import AsyncGenerator, Optional
from app.core.vector_store import get_vector_store
from app.services.llm import get_llm
from app.services.cache import get_cache


SYSTEM_PROMPT = """You are an expert codebase assistant. You help engineers understand, navigate, and fix code.

You are given relevant code snippets from the codebase as context. Use ONLY this context to answer questions.
If the context doesn't contain enough information, say so honestly.

Guidelines:
- Reference specific files and line numbers when possible
- Explain code clearly for the engineer's level
- When suggesting fixes, show the exact code change
- Mention related files or functions the user should also look at
- Be concise but thorough

Format your responses with markdown for readability."""


def build_context(results: list) -> str:
    """Build a context string from search results."""
    if not results:
        return "No relevant code found in the codebase."

    parts = []
    for i, r in enumerate(results, 1):
        parts.append(
            f"--- Result {i} (score: {r.score:.3f}) ---\n"
            f"File: {r.file_path} (lines {r.chunk.start_line}-{r.chunk.end_line})\n"
            f"Language: {r.chunk.language}\n\n"
            f"```{r.chunk.language}\n{r.chunk.content}\n```\n"
        )
    return "\n".join(parts)


async def query_codebase(
    question: str,
    repo_ids: Optional[list[str]] = None,
    top_k: int = 5,
    stream: bool = True,
) -> AsyncGenerator[str, None]:
    """RAG pipeline: retrieve → augment → generate (streaming)."""
    cache = get_cache()

    # Check cache
    cache_key = f"{','.join(repo_ids or ['all'])}:{question}"
    cached = cache.get("query", cache_key)
    if cached:
        yield cached
        return

    # Retrieve relevant chunks
    store = get_vector_store()
    results = store.search(query=question, repo_ids=repo_ids, top_k=top_k)

    # Build augmented prompt
    context = build_context(results)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"## Codebase Context\n\n{context}\n\n"
                f"## Question\n\n{question}"
            ),
        },
    ]

    # Generate with streaming
    llm = get_llm()
    full_response = []

    if stream:
        async for token in llm.stream(messages):
            full_response.append(token)
            yield token
    else:
        result = llm.complete(messages)
        full_response.append(result)
        yield result

    # Cache the full response
    complete = "".join(full_response)
    cache.set("query", cache_key, complete, ttl=1800)


def query_codebase_sync(
    question: str,
    repo_ids: Optional[list[str]] = None,
    top_k: int = 5,
) -> str:
    """Non-streaming version for eval pipeline."""
    store = get_vector_store()
    results = store.search(query=question, repo_ids=repo_ids, top_k=top_k)
    context = build_context(results)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"## Codebase Context\n\n{context}\n\n## Question\n\n{question}",
        },
    ]

    llm = get_llm()
    return llm.complete(messages)
