# CLAUDE.md — Agentic AI Course Repository

This file provides guidance for AI assistants (Claude and others) working in this repository.

---

## Repository Overview

This is an educational repository for the **Agentic AI Design Patterns** course (DeepLearning.AI, taught by Andrew Ng). It contains course modules (Jupyter notebooks + Python scripts) and a production-ready agentic AI web application demonstrating real-world patterns.

**Primary language:** Python 3.11

---

## Directory Structure

```
agentic-ai/
├── README.md                              # Course overview and quick start
├── CLAUDE.md                              # This file
├── agentic-ai-public/                     # Production FastAPI application
│   ├── main.py                            # FastAPI app, DB models, API endpoints
│   ├── src/
│   │   ├── planning_agent.py              # Multi-step planning orchestration
│   │   ├── agents.py                      # Research/Writer/Editor agent roles
│   │   └── research_tools.py             # Tool integrations (Tavily, arXiv, Wikipedia)
│   ├── templates/index.html               # Jinja2 web UI template
│   ├── static/                            # Images and logos
│   ├── docker/entrypoint.sh               # PostgreSQL + Uvicorn startup
│   ├── Dockerfile
│   └── requirements.txt
├── M2 Reflection Design Pattern/          # Module 2: reflection pattern labs
│   ├── graded-lab/
│   └── ungraded-lab/
├── M3 Tool Usage/                         # Module 3: tool use & function calling
│   ├── Email Assistant Workflow/
│   └── Graded Code Assignment/
├── M4 Practical Tips for Building Agents/ # Module 4: agent tips & best practices
│   ├── M4_UGL_1.ipynb
│   ├── research_tools.py
│   └── utils.py
├── M5 Patterns for Highly Scalable Agents/ # Module 5: multi-agent patterns
│   ├── graded/
│   └── ungraded/
└── .github/workflows/python-publish.yml   # PyPI publish on release
```

---

## Key Architecture: Production Application (`agentic-ai-public/`)

### Agent Workflow

The application implements a **multi-agent research pipeline**:

```
User Prompt
    │
    ▼
Planning Agent  ──► Creates structured multi-step plan (max 7 steps)
    │                Forces: Tavily web search → arXiv search → synthesis
    ▼
Executor Agent  ──► Runs each step in sequence, passing history forward
    │
    ├──► Research Agent  ──► Uses tools (Tavily, arXiv, Wikipedia)
    ├──► Writer Agent    ──► Produces 1500–3000 word academic report
    └──► Editor Agent    ──► Reviews and improves the draft
```

### Core Modules

| File | Responsibility |
|------|---------------|
| `main.py` | FastAPI app, SQLAlchemy models, HTTP endpoints, task threading |
| `src/planning_agent.py` | `planner_agent()` and `executor_agent_step()` |
| `src/agents.py` | `research_agent()`, `writer_agent()`, `editor_agent()` |
| `src/research_tools.py` | Tool definitions and implementations for LLM function calling |

### API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/` | Serve web UI |
| `GET` | `/api` | Health check |
| `POST` | `/generate_report` | Start async research task |
| `GET` | `/task_progress/{task_id}` | Poll step-by-step progress |
| `GET` | `/task_status/{task_id}` | Get final result |

### Database Schema

```python
class Task(Base):
    id: String (UUID, primary key)
    prompt: Text
    status: String  # "running" | "done" | "error"
    created_at: DateTime
    updated_at: DateTime
    result: Text    # JSON-serialized workflow result
```

---

## Development Setup

### Option 1: Docker (Recommended)

```bash
cd agentic-ai-public
cp .env.example .env  # add API keys
docker build -t fastapi-postgres-service .
docker run --rm -it -p 8000:8000 --env-file .env fastapi-postgres-service
# Visit http://localhost:8000
```

### Option 2: Local Python

```bash
cd agentic-ai-public
pip install -r requirements.txt
# Ensure PostgreSQL is running and DATABASE_URL is set
uvicorn main:app --reload --port 8000
```

### Required Environment Variables

```bash
OPENAI_API_KEY=...         # Required: LLM calls via AISuite/OpenAI
TAVILY_API_KEY=...         # Required: web search tool
DATABASE_URL=...           # PostgreSQL connection string (auto-set in Docker)
POSTGRES_USER=app          # Default
POSTGRES_PASSWORD=local    # Default
POSTGRES_DB=appdb          # Default
```

---

## Code Conventions

### Agent Functions

All agent functions return a tuple `(content: str, messages: list)`:

```python
def research_agent(topic, tools, history=None) -> tuple[str, list]:
    ...
    return content, messages
```

### Tool Definitions

Tools are defined in OpenAI function-calling format in `research_tools.py`:

```python
tool_definitions = [
    {
        "type": "function",
        "function": {
            "name": "tavily_search_tool",
            "description": "...",
            "parameters": { ... }
        }
    }
]

tool_map = {
    "tavily_search_tool": tavily_search_tool,
    "arxiv_search_tool": arxiv_search_tool,
    "wikipedia_search_tool": wikipedia_search_tool,
}
```

### Error Handling

- Agent functions use try-except with graceful degradation
- Tool implementations include retry logic with exponential backoff
- JSON parsing uses fallback strategies when LLM output isn't well-formed
- Database operations use SQLAlchemy session context managers

### LLM Client

The application uses **AISuite** (`aisuite`) as a unified multi-model client, enabling model swapping without code changes. The model is passed as a parameter to agent functions.

---

## Course Module Patterns

### M2 — Reflection Pattern
AI systems iteratively critique and improve their own outputs. Applied to SQL generation, chart visualization, flashcard generation, and PII removal. Labs are Jupyter notebooks.

### M3 — Tool Usage Pattern
Agents use external tools via OpenAI function calling. Tools: Tavily (web), arXiv (academic), Wikipedia (reference). Also covers AISuite and Model Context Protocol (MCP).

### M4 — Practical Tips
Best practices for building reliable agents: prompt engineering, context management, error handling, debugging. Contains `research_tools.py` and `utils.py` helper scripts.

### M5 — Scalable Agent Patterns
Multi-agent orchestration at scale: sequential pipelines, role specialization, context passing between agents.

---

## CI/CD

The `.github/workflows/python-publish.yml` workflow triggers on GitHub Release publication and publishes a Python package to PyPI via trusted publishing (no secrets required).

---

## Testing

There is no automated test suite. Testing approaches:
- **Jupyter notebooks** — interactive unit/integration testing during development
- **FastAPI Swagger UI** — available at `http://localhost:8000/docs` when running locally
- **Web UI** — end-to-end testing at `http://localhost:8000`

When adding new tools or agents, test interactively via the Swagger UI before integrating into the pipeline.

---

## Common Tasks for AI Assistants

### Adding a New Tool

1. Implement the tool function in `src/research_tools.py`
2. Add its OpenAI-format definition to `tool_definitions` list
3. Register it in `tool_map` dict
4. Test via Swagger UI at `/docs`

### Modifying the Agent Pipeline

1. Edit `src/planning_agent.py` to change step orchestration
2. Edit `src/agents.py` to change individual agent behavior
3. The planner enforces a max of 7 steps and mandatory Tavily + arXiv steps

### Adding a New API Endpoint

1. Add the route in `main.py`
2. Define a Pydantic request model if needed
3. For long-running tasks, follow the `generate_report` / `task_progress` async pattern

### Updating the Web UI

- Edit `templates/index.html` (Jinja2 + Bootstrap 5 + Marked.js for Markdown rendering)
- Static assets go in `static/`
