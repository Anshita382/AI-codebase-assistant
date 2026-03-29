from typing import AsyncGenerator
from app.services.repo_manager import get_repo_manager
from app.services.llm import get_llm


DEPENDENCY_PROMPT = """You are a codebase architect analyzing dependencies.

Given a dependency graph (imports/requires between files), provide:
1. **Architecture Overview**: How the codebase is structured
2. **Key Modules**: The most important/central files
3. **Dependency Flow**: How data and control flows through the system
4. **Circular Dependencies**: Any problematic circular imports
5. **Suggestions**: How to improve the architecture

Be specific — reference actual file names and import paths."""


async def trace_dependencies(
    repo_id: str,
    target_file: str = None,
) -> AsyncGenerator[str, None]:
    """Analyze dependency graph for a repo or specific file."""
    manager = get_repo_manager()
    dep_graph = manager.get_dependencies(repo_id)

    if target_file:
        # Filter to deps related to target file
        relevant_edges = [
            e for e in dep_graph["edges"]
            if e["from"] == target_file or e["to"] == target_file
        ]
        relevant_nodes = set()
        for e in relevant_edges:
            relevant_nodes.add(e["from"])
            relevant_nodes.add(e["to"])
        nodes = [n for n in dep_graph["nodes"] if n["id"] in relevant_nodes]
        edges = relevant_edges
    else:
        nodes = dep_graph["nodes"]
        edges = dep_graph["edges"]

    graph_text = "## Dependency Graph\n\n"
    graph_text += f"**Files:** {len(nodes)}\n"
    graph_text += f"**Import relationships:** {len(edges)}\n\n"

    if nodes:
        graph_text += "### Files\n"
        for n in nodes[:50]:
            graph_text += f"- `{n['id']}` ({n['language']})\n"

    if edges:
        graph_text += "\n### Import Edges\n"
        for e in edges[:100]:
            graph_text += f"- `{e['from']}` → `{e['to']}`\n"

    messages = [
        {"role": "system", "content": DEPENDENCY_PROMPT},
        {"role": "user", "content": graph_text},
    ]

    llm = get_llm()
    async for token in llm.stream(messages):
        yield token
