import uuid
from app.models import CodeChunk
from app.core.parser import get_file_summary


def chunk_code(
    file_path: str,
    content: str,
    language: str,
    repo_id: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[CodeChunk]:
    """Split source code into overlapping chunks with metadata."""
    lines = content.split("\n")
    chunks = []

    # Prepend file summary to first chunk for better context
    file_summary = get_file_summary(file_path, content, language)

    current_chunk_lines = []
    current_size = 0
    start_line = 1

    for i, line in enumerate(lines, 1):
        line_len = len(line) + 1  # +1 for newline
        current_chunk_lines.append(line)
        current_size += line_len

        if current_size >= chunk_size:
            chunk_text = "\n".join(current_chunk_lines)

            # Add file context to first chunk
            if start_line == 1:
                chunk_text = f"[{file_summary}]\n\n{chunk_text}"

            chunks.append(CodeChunk(
                id=str(uuid.uuid4())[:12],
                repo_id=repo_id,
                file_path=file_path,
                content=chunk_text,
                language=language,
                start_line=start_line,
                end_line=i,
            ))

            # Calculate overlap: keep last N characters worth of lines
            overlap_lines = []
            overlap_size = 0
            for prev_line in reversed(current_chunk_lines):
                overlap_size += len(prev_line) + 1
                if overlap_size >= chunk_overlap:
                    break
                overlap_lines.insert(0, prev_line)

            current_chunk_lines = overlap_lines
            current_size = sum(len(l) + 1 for l in current_chunk_lines)
            start_line = i - len(overlap_lines) + 1

    # Don't forget the last chunk
    if current_chunk_lines:
        chunk_text = "\n".join(current_chunk_lines)
        if not chunks:  # Only chunk — add summary
            chunk_text = f"[{file_summary}]\n\n{chunk_text}"

        chunks.append(CodeChunk(
            id=str(uuid.uuid4())[:12],
            repo_id=repo_id,
            file_path=file_path,
            content=chunk_text,
            language=language,
            start_line=start_line,
            end_line=len(lines),
        ))

    return chunks
