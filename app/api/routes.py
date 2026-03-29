import json
from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse
from sse_starlette.sse import EventSourceResponse

from app.api.schemas import (
    QueryRequest, RepoResponse, GitHubUploadRequest,
    EvalRequest, EvalResult, HealthResponse,
)
from app.services.repo_manager import get_repo_manager
from app.services.cache import get_cache
from app.agents.qa_agent import query_codebase
from app.agents.explain_agent import explain_file, suggest_fix
from app.agents.dependency_agent import trace_dependencies

router = APIRouter(prefix="/api")


# ── Health ──────────────────────────────────────────────
@router.get("/health", response_model=HealthResponse)
async def health_check():
    cache = get_cache()
    manager = get_repo_manager()
    return HealthResponse(
        status="healthy",
        redis_connected=cache.is_connected,
        repos_count=len(manager.list_repos()),
    )


# ── Repos ───────────────────────────────────────────────
@router.post("/repos/upload", response_model=RepoResponse)
async def upload_repo(file: UploadFile = File(...)):
    if not file.filename.endswith(".zip"):
        raise HTTPException(400, "Only .zip files are supported")

    content = await file.read()
    if len(content) > 100_000_000:  # 100MB limit
        raise HTTPException(400, "File too large (max 100MB)")

    manager = get_repo_manager()
    repo = await manager.upload_zip(content, file.filename)

    return RepoResponse(
        id=repo.id,
        name=repo.name,
        file_count=repo.file_count,
        chunk_count=repo.chunk_count,
        languages=repo.languages,
        status=repo.status,
        indexed_at=repo.indexed_at,
    )


@router.get("/repos", response_model=list[RepoResponse])
async def list_repos():
    manager = get_repo_manager()
    return [
        RepoResponse(
            id=r.id, name=r.name, file_count=r.file_count,
            chunk_count=r.chunk_count, languages=r.languages,
            status=r.status, indexed_at=r.indexed_at,
        )
        for r in manager.list_repos()
    ]


@router.delete("/repos/{repo_id}")
async def delete_repo(repo_id: str):
    manager = get_repo_manager()
    if not manager.delete_repo(repo_id):
        raise HTTPException(404, "Repo not found")
    return {"status": "deleted"}


@router.get("/repos/{repo_id}/files")
async def get_repo_files(repo_id: str):
    manager = get_repo_manager()
    if not manager.get_repo(repo_id):
        raise HTTPException(404, "Repo not found")
    return manager.get_files(repo_id)


@router.get("/repos/{repo_id}/dependencies")
async def get_dependencies(repo_id: str):
    manager = get_repo_manager()
    if not manager.get_repo(repo_id):
        raise HTTPException(404, "Repo not found")
    return manager.get_dependencies(repo_id)


# ── Query (SSE streaming) ──────────────────────────────
@router.post("/query")
async def query(request: QueryRequest):
    manager = get_repo_manager()

    # Validate repo_ids
    if request.repo_ids:
        for rid in request.repo_ids:
            repo = manager.get_repo(rid)
            if not repo:
                raise HTTPException(404, f"Repo {rid} not found")
            if repo.status != "ready":
                raise HTTPException(400, f"Repo {rid} is not ready (status: {repo.status})")

    async def event_generator():
        try:
            if request.mode == "qa":
                gen = query_codebase(
                    question=request.question,
                    repo_ids=request.repo_ids,
                    top_k=request.top_k,
                )
            elif request.mode == "explain":
                if not request.file_path or not request.repo_ids:
                    yield {"event": "error", "data": "file_path and repo_ids required for explain mode"}
                    return
                gen = explain_file(
                    repo_id=request.repo_ids[0],
                    file_path=request.file_path,
                )
            elif request.mode == "fix":
                if not request.repo_ids:
                    yield {"event": "error", "data": "repo_ids required for fix mode"}
                    return
                gen = suggest_fix(
                    question=request.question,
                    repo_id=request.repo_ids[0],
                )
            elif request.mode == "deps":
                if not request.repo_ids:
                    yield {"event": "error", "data": "repo_ids required for deps mode"}
                    return
                gen = trace_dependencies(
                    repo_id=request.repo_ids[0],
                    target_file=request.file_path,
                )
            else:
                yield {"event": "error", "data": f"Unknown mode: {request.mode}"}
                return

            async for token in gen:
                yield {"event": "token", "data": token}

            yield {"event": "done", "data": ""}

        except Exception as e:
            yield {"event": "error", "data": str(e)}

    return EventSourceResponse(event_generator())


# ── Eval ────────────────────────────────────────────────
@router.post("/eval/run", response_model=EvalResult)
async def run_eval(request: EvalRequest):
    from app.agents.qa_agent import query_codebase_sync
    import os

    dataset_path = request.dataset_path or "tests/eval_dataset.json"
    if not os.path.exists(dataset_path):
        raise HTTPException(404, "Eval dataset not found")

    with open(dataset_path) as f:
        dataset = json.load(f)

    results = []
    correct = 0

    for item in dataset:
        question = item["question"]
        expected_keywords = item.get("expected_keywords", [])

        answer = query_codebase_sync(
            question=question,
            repo_ids=[request.repo_id],
        )

        # Check if expected keywords are in the answer
        matches = sum(
            1 for kw in expected_keywords
            if kw.lower() in answer.lower()
        )
        is_correct = matches >= len(expected_keywords) * 0.5 if expected_keywords else True

        if is_correct:
            correct += 1

        results.append({
            "question": question,
            "answer_preview": answer[:200],
            "expected_keywords": expected_keywords,
            "matched_keywords": matches,
            "correct": is_correct,
        })

    total = len(dataset)
    accuracy = (correct / total * 100) if total > 0 else 0

    return EvalResult(
        total=total,
        correct=correct,
        accuracy=round(accuracy, 1),
        results=results,
    )
