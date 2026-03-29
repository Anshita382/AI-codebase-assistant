from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
import os

from app.api.routes import router
from app.config import get_settings

app = FastAPI(
    title="AI Codebase Assistant",
    description="RAG-powered codebase Q&A, explanation, and dependency tracing",
    version="1.0.0",
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# API routes
app.include_router(router)

# Serve frontend
FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "..", "frontend")


@app.get("/")
async def serve_frontend():
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))


# Ensure repos_data directory exists
settings = get_settings()
os.makedirs(settings.repos_dir, exist_ok=True)


@app.on_event("startup")
async def startup():
    print("🔥 AI Codebase Assistant is running")
    print(f"   LLM Provider: {settings.llm_provider}")
    print(f"   Model: {settings.llm_model}")
    print(f"   Repos dir: {settings.repos_dir}")
