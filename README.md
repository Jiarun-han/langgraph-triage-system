# Intelligent Triage System based on LangGraph

A RAG-powered intelligent triage chatbot built with LangGraph, FastAPI, and Gradio. The system uses a state-graph workflow to analyze user intent, retrieve health records from a vector store, grade document relevance, and generate accurate responses.

## Architecture

```
User Input
  └─► [agent] Intent analysis
        ├─► No tool needed → END (direct reply)
        └─► Tool call → [call_tools] Parallel execution
              ├─► retrieve (RAG) → [grade_documents] Relevance scoring
              │     ├─► relevant  → [generate] → END
              │     └─► irrelevant → [rewrite] → [agent]  (max 3 retries)
              └─► multiply (calc) → [generate] → END
```

## Features

- **LangGraph state graph** — multi-node workflow with conditional routing
- **Parallel tool execution** — `ParallelToolNode` runs multiple tools concurrently via `ThreadPoolExecutor`
- **Dual persistence** — `PostgresSaver` (in-thread checkpoints) + `PostgresStore` (cross-thread user memory)
- **RAG pipeline** — ChromaDB vector store + relevance grading + query rewriting
- **FastAPI backend** — `/v1/chat/completions` endpoint with streaming (SSE) and non-streaming modes
- **Gradio frontend** — user registration, login, session management, and history loading
- **Multi-provider LLM** — supports OpenAI, Qwen (DashScope), OneAPI, and Ollama

## Project Structure

```
L1-Project-2/
├── main.py              # FastAPI server entry point
├── ragAgent.py          # LangGraph state graph, nodes, and routing logic
├── webUI.py             # Gradio frontend
├── vectorSave.py        # PDF parsing and ChromaDB ingestion
├── apiTest.py           # API test script
├── docker-compose.yml   # PostgreSQL service
├── requirements.txt     # Python dependencies
├── .env.example         # Environment variable template
├── input/               # Source PDF files
├── output/              # Log files
├── prompts/             # Prompt template files
├── chromaDB/            # ChromaDB vector store (auto-generated)
└── utils/
    ├── config.py         # Centralized configuration
    ├── llms.py           # LLM initialization
    ├── tools_config.py   # Tool definitions
    ├── pdfSplitTest_Ch.py # Chinese PDF parser
    └── pdfSplitTest_En.py # English PDF parser
```

## Quick Start

### 1. Prerequisites

- Python 3.11+
- Docker Desktop

### 2. Clone and install dependencies

```bash
git clone <repo-url>
cd L1-Project-2
pip install -r requirements.txt
```

### 3. Configure environment variables

```bash
cp .env.example .env
# Edit .env and fill in your API keys
```

### 4. Start PostgreSQL

```bash
docker-compose up -d
```

After the container starts, install `pgvector` inside it (required by `PostgresStore`):

```bash
# Open a shell in the container via Docker Desktop, then run:
apt update && apt install -y git build-essential postgresql-server-dev-15
git clone --branch v0.7.0 https://github.com/pgvector/pgvector.git
cd pgvector && make && make install
```

### 5. Ingest PDF documents

```bash
python vectorSave.py
```

### 6. Start the API server

```bash
python main.py
```

### 7. Start the Web UI

```bash
python webUI.py
# Open http://127.0.0.1:7860 in your browser
```

## LLM Providers

Set `LLM_TYPE` in `utils/config.py` (or via environment variable):

| Value | Provider |
|---|---|
| `qwen` | Alibaba DashScope (default) |
| `openai` | OpenAI GPT |
| `oneapi` | OneAPI gateway |
| `ollama` | Local Ollama |

## API

### POST `/v1/chat/completions`

```json
{
  "messages": [{"role": "user", "content": "Query health record for Zhang Sanjiu"}],
  "stream": false,
  "userId": "user123",
  "conversationId": "conv456"
}
```

## Notes

- `chromaDB/` is excluded from version control. Run `vectorSave.py` to regenerate it.
- `output/app.log` is excluded from version control.
- Never commit `.env` — use `.env.example` as a template.
- The `langchain_openai` embedding fix: set `check_embedding_ctx_length = False` in `langchain_openai/embeddings/base.py` if you encounter a 400 error with Qwen embeddings.
