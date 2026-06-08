# Autonomous Author-Publisher Research & Discovery Agent System

A fully functional multi-agent AI pipeline for New Edge SoftSol's platform. It automatically discovers, scrapes, validates, and indexes academic authors, publishers, textbooks, and ISBNs from the web, storing them in a semantic vector search engine (ChromaDB or local file-based database) with an RAG natural language interface and Model Context Protocol (MCP) server support.

---

## System Architecture

The system utilizes a multi-agent swarm architecture to conduct end-to-end research, scraping, curation, and indexing:

```mermaid
graph TD
    Topic[Research Topic / CLI / API] --> Swarm[AcademicSwarm Orchestrator]
    Swarm --> ResearchAgent[ResearchAgent - Search Web]
    ResearchAgent --> Links[Discovered URLs]
    Links --> ScraperAgent[ScraperAgent - Scraping & Semantic Extraction]
    ScraperAgent --> Candidates[Candidate Academic Records]
    Candidates --> ValidatorAgent[ValidatorAgent - Deduplication & Validations]
    ValidatorAgent --> SelfCorrect[Self-Correcting Loop - Refines Missing Fields]
    SelfCorrect -.-> |Re-triggers Search & Scrape| ResearchAgent
    ValidatorAgent --> CleanRecords[Clean Records]
    CleanRecords --> IndexerAgent[IndexerAgent - Database Writer]
    IndexerAgent --> VectorStore[(ChromaDB / JSON Vector Store)]
```

### Swarm Agent Breakdown
1. **ResearchAgent**: Queries search engines for academic websites, publishers, and catalogs matching a topic.
2. **ScraperAgent**: Uses BeautifulSoup (with requests and optional Playwright support) to fetch webpages and extracts raw text, candidate tables, and ISBN formats.
3. **ValidatorAgent**: Automatically filters duplicate records, verifies ISBN validity, and coordinates the self-correction loop. If a field is missing, it formulates a targeted query to fetch it.
4. **IndexerAgent**: Generates embeddings (using local SentenceTransformers, OpenAI, or Gemini) and indexes the clean metadata inside the vector database.

---

## Directory Structure

```
g:\project\intern pro\
├── .env                  # Configuration and API keys
├── requirements.txt      # Python dependencies
├── main.py               # Main CLI and entry point
├── mcp_server.py         # MCP stdio server
├── agents/               # Swarm agents definitions
│   ├── __init__.py
│   ├── research_agent.py
│   ├── scraper_agent.py
│   ├── validator_agent.py
│   ├── indexer_agent.py
│   └── swarm.py
├── scraper/              # Semantic scraping and LLM parsing
│   ├── __init__.py
│   ├── semantic_scraper.py
│   └── self_correcting.py
├── vector_store/         # Embedding generation and database
│   ├── __init__.py
│   └── chroma_store.py
├── api/                  # FastAPI REST app
│   ├── __init__.py
│   └── app.py
└── README.md             # Documentation
```

---

## Installation & Setup

### 1. Prerequisites
- Python 3.13.0 (or newer)
- SQLite (for ChromaDB support, automatically handles fallbacks)

### 2. Setup Virtual Environment
Initialize and activate the environment, then install the dependencies:
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Configure Environment Variables
Create or edit the `.env` file in the root directory:
```env
# API Keys (at least one is recommended for LLM features)
OPENAI_API_KEY=your_openai_api_key_here
GEMINI_API_KEY=your_gemini_api_key_here

# Embeddings Choices: 'openai', 'gemini', or 'local' (HuggingFace SentenceTransformers offline fallback)
EMBEDDING_PROVIDER=local

# LLM Provider: 'openai', 'gemini', or 'mock' (local regex parser fallback for keyless tests)
LLM_PROVIDER=mock

# Vector Database Path
VECTOR_DB_DIR=./db_vector
```

---

## Usage Guide

You can run the system in CLI, API, or MCP server mode.

### 1. Command-Line Interface (CLI)

#### Run Swarm Discovery
Query the web, validate records, and index them in the database:
```powershell
python main.py --run-swarm "AI Textbooks after 2020" --depth 3 --provider mock
```

#### Run Semantic Database Search
Ask the database questions in natural language. The system retrieves matches and uses RAG to synthesize a detailed response:
```powershell
python main.py --search "Find all authors who published AI textbooks after 2020" --provider mock
```

### 2. FastAPI REST Server
Start the API server:
```powershell
python main.py --start-api
```
The server will run on `http://127.0.0.1:8000`.

#### REST API Endpoints
- **Health Check**: `GET /health`
  - Returns engine status and loaded embeddings providers.
- **Trigger Swarm**: `POST /discover`
  - Input: `{"topic": "Quantum Computing Books", "depth": 3}`
  - Initiates the background agent discovery and indexes findings.
- **Semantic Query (RAG)**: `POST /search`
  - Input: `{"query": "Identify books on machine learning with their ISBNs", "limit": 5}`
  - Returns the LLM-synthesized answer alongside raw database results.
- **List All Records**: `GET /records`
  - Lists all currently indexed records inside the database.

---

## Model Context Protocol (MCP) Server

The system integrates a Model Context Protocol (MCP) server that runs over `stdio`, allowing seamless integration with Claude Desktop, cursor, or any other MCP-compatible client.

### Exposed MCP Tools
1. `research_topic(topic, depth)`: Routes to the ResearchAgent, scrapes findings, runs validation, and indexes.
2. `query_database(query, limit)`: Performs a semantic vector query on the indexed database.
3. `get_stats()`: Returns total item count in the database.
4. `route_query(query)`: Intelligently evaluates a user's natural language command, deciding whether to search the database or trigger discovery.

### Connecting to Claude Desktop
Add the following configuration block under `mcpServers` in your `claude_desktop_config.json`:
```json
"author-publisher-swarm": {
  "command": "python",
  "args": [
    "g:\\project\\intern pro\\main.py",
    "--start-mcp"
  ],
  "env": {
    "LLM_PROVIDER": "mock",
    "EMBEDDING_PROVIDER": "local",
    "VECTOR_DB_DIR": "g:\\project\\intern pro\\db_vector"
  }
}
```
Replace the paths with absolute paths matching your setup if you deploy to a different folder.
