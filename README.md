# Multi-Agent Market Research and Business Decision System

An AI-powered decision-support platform designed to automate market research, competitor analysis, customer intelligence, RAG-based document exploration, and data-driven business decisions using **Agentic AI** and **LangGraph**.

---

## Architecture Overview

```
                                    +-----------------------------------------+
                                    |        Frontend SPA (HTML / JS / CSS)   |
                                    +-----------------------------------------+
                                                         | (REST / SSE)
                                                         v
                                    +-----------------------------------------+
                                    |         FastAPI Application Server      |
                                    +-----------------------------------------+
                                       |                  |                 |
                +----------------------+                  |                 +-----------------------+
                v                                         v                                         v
   +---------------------------+             +--------------------------+             +--------------------------+
   |   Research LangGraph      |             |   Decision LangGraph     |             |   RAG & Tool Layer       |
   |   (Cyclic Quality Gate)   |             |   (Multi-Criteria DAG)   |             |   - FAISS Vector DB      |
   |   Researcher -> Analyst   |             |   Option Research        |             |   - Web Search Tool      |
   |   -> Strategist -> Critic |             |   -> Criteria Evaluation |             |   - Financial Data Tool  |
   |   -> [Orchestrator/Loop]  |             |   -> Weighted Scoring    |             |   - Document Loader      |
   +---------------------------+             |   -> Risk & Mitigation   |             +--------------------------+
                |                            +--------------------------+                           |
                +-----------------------------------------+-----------------------------------------+
                                                          v
                                             +--------------------------+
                                             |   SQLAlchemy (SQLite)    |
                                             |   Sessions, Reports,     |
                                             |   Sources, Decisions     |
                                             +--------------------------+
```

### The 5 Specialized AI Agents

1. **Researcher Agent (`ResearcherAgent`)**:
   - Discovers market data, competitors, and trends across Web Search, Financial APIs, and RAG document indexes.
   - Dynamically enriches queries with critique feedback during iterative refinements.
2. **Analyst Agent (`AnalystAgent`)**:
   - Synthesizes raw evidence into categorized findings (*Market Size*, *Competitor Positioning*, *Customer Pain Points*, *Regulatory Hurdles*).
   - Identifies pattern consensus vs. contradictions.
3. **Strategist Agent (`StrategistAgent`)**:
   - Translates findings into actionable business recommendations tagged with priority levels (`HIGH`, `MEDIUM`), estimated time horizons, and expected business impact.
4. **Critic Agent (`CriticAgent` - Quality Gatekeeper)**:
   - Validates evidence grounding and checks completeness across expected research categories.
   - Computes a mathematical **Validation Quality Score**. If the score is below the threshold (`< 0.70`), it triggers a refinement loop back to the Researcher with specific gap instructions.
5. **Orchestrator Agent (`OrchestratorAgent`)**:
   - Synthesizes findings, roadmaps, and validations into executive briefings and comprehensive strategic reports.

---

## Features

- **Multi-Agent Research Pipeline**: Automated 5-stage research execution with real-time SSE progress streaming.
- **Business Decision Intelligence**: Multi-criteria weighted decision matrix (MCDA) evaluating competing options, trade-offs, and risk mitigations.
- **RAG Knowledge Base**: Semantic search and document upload (`.pdf`, `.csv`, `.md`, `.txt`) powered by FAISS vector indexing.
- **Multi-Turn Strategic Chat**: Advisory chat session with conversational memory and agent persona selection.
- **Multi-Format Report Export**: Instant export of research reports to print-ready **HTML**, **Markdown**, and structured **JSON**.
- **Interactive Web UI**: Modern responsive single-page application mounted at `/`.
- **Fault-Tolerant Offline Fallbacks**: Built-in deterministic embedder and offline intelligence synthesizers ensure zero downtime even without external LLM/Search API keys.

---

## Getting Started

### Prerequisites
- Python 3.11+ (tested on Python 3.13)
- Windows / macOS / Linux

### 1. Environment Setup

```powershell
# Clone the repository
cd c:\projects\MarketResearchAI

# Activate virtual environment
backend\.venv\Scripts\Activate.ps1   # Windows PowerShell
# source backend/.venv/bin/activate  # macOS / Linux
```

### 2. Configure Environment Variables (Optional)

Create or update `.env` in the root folder:

```env
# Database
DATABASE_URL=sqlite+aiosqlite:///./market_research.db

# LLM Configuration (Optional: defaults to local/mock/offline fallback)
LLM_PROVIDER=freellmapi
LLM_BASE_URL=http://localhost:3001/v1
LLM_MODEL=nemotron-3-ultra-550b
LLM_API_KEY=your_llm_api_key

# External Search & Financial Data (Optional: high-fidelity mock fallback provided)
WEB_SEARCH_API_KEY=your_tavily_or_serper_key
FINANCIAL_DATA_API_KEY=your_financial_api_key

# Security
SECRET_KEY=your-32-character-production-secret-key
```

### 3. Launch the Application

```powershell
# Set backend directory in PYTHONPATH and start uvicorn
$env:PYTHONPATH="backend"
backend\.venv\Scripts\uvicorn app.main:app --host 127.0.0.1 --port 8001 --reload
```

---

## Access Points

| Service | URL |
|---|---|
| **Web Application (SPA)** | [http://127.0.0.1:8001/](http://127.0.0.1:8001/) |
| **Interactive API Docs (Swagger)** | [http://127.0.0.1:8001/docs](http://127.0.0.1:8001/docs) |
| **Alternative Docs (ReDoc)** | [http://127.0.0.1:8001/redoc](http://127.0.0.1:8001/redoc) |
| **Health Check** | [http://127.0.0.1:8001/health](http://127.0.0.1:8001/health) |

---

## Running the Automated Test Suite

To run all unit and integration tests:

```powershell
$env:PYTHONPATH="backend"
$env:TESTING="true"
backend\.venv\Scripts\pytest backend\tests -v -p no:cov
```

**Test Coverage Highlights**:
- `test_researcher_agent`: Source gathering & data extraction.
- `test_analyst_agent`: Finding synthesis & insight clustering.
- `test_strategist_agent`: Actionable recommendation generation.
- `test_critic_agent`: Evidence validation & quality scoring.
- `test_orchestrator_agent`: Final report synthesis.
- `test_research_lifecycle`: Research session creation, retrieval, execution, and report export.
- `test_decisions_lifecycle`: Decision session creation, weighted scoring, and risk analysis.
- `test_rag_endpoints`: Vector store document addition and semantic retrieval.
- `test_chat_endpoints`: Multi-turn conversational chat sessions.
- `test_workflows`: LangGraph compilation and state machine validation.

---

## Project Structure

```
MarketResearchAI/
├── .env                         # Root configuration
├── README.md                    # Project documentation
├── backend/
│   ├── .env                     # Backend configuration
│   ├── pytest.ini               # Pytest settings
│   ├── requirements.txt         # Python dependencies
│   ├── app/
│   │   ├── main.py              # FastAPI application & lifespan
│   │   ├── config.py            # Pydantic Settings configuration
│   │   ├── database.py          # Async SQLAlchemy engine & sessions
│   │   ├── agents/              # 5 Specialized Agent implementations
│   │   │   ├── base.py          # BaseAgent & AgentState dataclass
│   │   │   ├── researcher.py    # ResearcherAgent
│   │   │   ├── analyst.py       # AnalystAgent
│   │   │   ├── strategist.py    # StrategistAgent
│   │   │   ├── critic.py        # CriticAgent
│   │   │   └── orchestrator.py  # OrchestratorAgent
│   │   ├── workflows/           # LangGraph StateGraph definitions
│   │   │   ├── research_graph.py# Cyclic Research Pipeline
│   │   │   └── decision_graph.py# Multi-Criteria Decision Pipeline
│   │   ├── tools/               # Tool registry & integrations
│   │   │   ├── registry.py      # Global ToolRegistry
│   │   │   ├── web_search.py    # Tavily, Serper & fallback search
│   │   │   ├── financial_data.py# Financial data & metrics generator
│   │   │   └── document_loader.py# File loader & RAG bridge
│   │   ├── services/            # Business logic layer
│   │   │   ├── research_service.py # Research execution & export
│   │   │   ├── decision_service.py # Decision evaluation & scoring
│   │   │   └── rag_service.py   # FAISS embedding & retrieval
│   │   ├── models/              # SQLAlchemy database models
│   │   │   ├── research.py      # ResearchSession & ResearchSource
│   │   │   ├── decision.py      # DecisionSession
│   │   │   └── chat.py          # ChatSession & ChatMessage
│   │   ├── schemas/             # Pydantic request/response schemas
│   │   ├── api/v1/              # FastAPI router endpoints
│   │   └── static/
│   │       └── index.html       # Single-Page Application (SPA)
│   └── tests/                   # Integration and unit test suite
```

---

## Deployment

### Option 1: Docker Compose (Recommended)

1. **Build and start the container:**
   ```bash
   docker compose up --build -d
   ```
2. **Access the application:**
   - Web Application: [http://localhost:8001](http://localhost:8001)
   - Swagger API Docs: [http://localhost:8001/docs](http://localhost:8001/docs)
   - Healthcheck: [http://localhost:8001/api/v1/health](http://localhost:8001/api/v1/health)

3. **Stop the container:**
   ```bash
   docker compose down
   ```

### Option 2: Standalone Docker

```bash
# Build the image
docker build -t market-research-ai .

# Run the container
docker run -d -p 8001:8000 \
  -v $(pwd)/data:/app/data \
  --name market-research-ai \
  market-research-ai
```

### Option 3: Cloud PaaS (Render / Railway / Fly.io / GCP Cloud Run)

- **Dockerfile Detection:** All modern cloud platforms automatically detect the root `Dockerfile`.
- **Port:** The application binds to `${PORT:-8000}` automatically via environment variable.
- **Persistent Disk:** Attach a persistent volume at `/app/data` to preserve the SQLite database and FAISS vector index between deploys.

### Option 4: Linux VPS / Bare Metal (Systemd + Nginx)

1. Clone repository to `/var/www/MarketResearchAI`.
2. Create python virtualenv and install requirements:
   ```bash
   python3 -m venv backend/.venv
   backend/.venv/bin/pip install -r backend/requirements.txt
   ```
3. Run via `./start.sh` or create a systemd service pointing to `start.sh`.

---

## License

MIT License. Designed for strategic AI market research and automated decision analysis.
