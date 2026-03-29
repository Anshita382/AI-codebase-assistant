# 🔥 AI-Native Codebase Assistant (RAG + Agents)

> Upload any repo → parse → chunk → embed → semantic search + Q&A agent that explains files, traces dependencies, and suggests fixes.

## Features

- **Multi-repo support** — manage and query across multiple codebases
- **Streaming responses** — real-time token streaming via SSE
- **RAG pipeline** — chunk → embed → FAISS vector search → LLM answer
- **Dependency tracing** — automatic import/require graph analysis
- **Code explanation** — file-level and function-level explanations
- **Fix suggestions** — context-aware bug fix recommendations
- **Eval pipeline** — accuracy % on predefined Q&A benchmarks
- **Redis caching** — cache embeddings and repeated queries
- **Beautiful UI** — dark-themed dashboard for repo management and chat

## Architecture

```
┌─────────────┐     ┌──────────────┐     ┌─────────────┐
│   Frontend   │────▶│   FastAPI     │────▶│  LLM (OpenAI│
│   (HTML/JS)  │◀────│   Backend     │◀────│  or local)  │
└─────────────┘     └──────┬───────┘     └─────────────┘
                           │
                    ┌──────┼───────┐
                    │      │       │
               ┌────▼──┐ ┌▼────┐ ┌▼─────┐
               │ FAISS  │ │Redis│ │Parser │
               │Vectors │ │Cache│ │Engine │
               └────────┘ └─────┘ └───────┘
```

## Quick Start (< 1 hour)

### 1. Clone & Setup

```bash
git clone <your-repo-url>
cd codebase-assistant

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
cp .env.example .env
# Edit .env with your OpenAI API key (or use local LLM)
```

### 3. Start Services

**Option A: Docker (recommended)**
```bash
docker-compose up -d
```

**Option B: Manual**
```bash
# Terminal 1: Start Redis (or use Docker just for Redis)
docker run -d -p 6379:6379 redis:alpine

# Terminal 2: Start the app
uvicorn app.main:app --reload --port 8000
```

### 4. Open the UI

Navigate to `http://localhost:8000` — upload a repo zip and start asking questions!

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/repos/upload` | Upload repo (zip file) |
| POST | `/api/repos/upload-github` | Clone from GitHub URL |
| GET | `/api/repos` | List all indexed repos |
| DELETE | `/api/repos/{repo_id}` | Delete a repo |
| POST | `/api/query` | Ask a question (streaming SSE) |
| GET | `/api/repos/{repo_id}/files` | List files in a repo |
| GET | `/api/repos/{repo_id}/dependencies` | Get dependency graph |
| POST | `/api/eval/run` | Run eval pipeline |
| GET | `/api/health` | Health check |

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | — | Your OpenAI API key |
| `LLM_PROVIDER` | `openai` | `openai` or `local` |
| `LLM_MODEL` | `gpt-4o-mini` | Model name |
| `LOCAL_LLM_URL` | `http://localhost:11434` | Ollama/local LLM URL |
| `REDIS_URL` | `redis://localhost:6379` | Redis connection |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model |
| `CHUNK_SIZE` | `1000` | Characters per chunk |
| `CHUNK_OVERLAP` | `200` | Overlap between chunks |
| `TOP_K` | `5` | Number of results to retrieve |

## Eval Pipeline

```bash
# Run accuracy evaluation
python -m scripts.run_eval

# Add custom test cases in tests/eval_dataset.json
```

## Project Structure

```
codebase-assistant/
├── app/
│   ├── main.py              # FastAPI app + routes
│   ├── config.py             # Settings & env vars
│   ├── api/
│   │   ├── routes.py         # API endpoint handlers
│   │   └── schemas.py        # Pydantic models
│   ├── core/
│   │   ├── parser.py         # Code file parser
│   │   ├── chunker.py        # Text chunking engine
│   │   ├── embedder.py       # Embedding generation
│   │   └── vector_store.py   # FAISS vector store
│   ├── agents/
│   │   ├── qa_agent.py       # Q&A agent with RAG
│   │   ├── explain_agent.py  # Code explanation agent
│   │   └── dependency_agent.py # Dependency tracing
│   ├── services/
│   │   ├── repo_manager.py   # Repo upload/indexing
│   │   ├── cache.py          # Redis caching layer
│   │   └── llm.py            # LLM provider abstraction
│   └── models/
│       └── repo.py           # Data models
├── frontend/
│   └── index.html            # Single-file UI
├── tests/
│   ├── test_api.py           # API tests
│   ├── test_pipeline.py      # Pipeline tests
│   └── eval_dataset.json     # Eval Q&A pairs
├── scripts/
│   └── run_eval.py           # Eval runner
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## License

MIT
