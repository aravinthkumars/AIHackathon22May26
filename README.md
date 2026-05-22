# 🚁 DroneLogix AI — Intelligent Travel & Logistics Platform

> AI Hackathon Project | Multi-Agent RAG System | Drone-First Delivery Intelligence

---

## Architecture

```
React UI → FastAPI → LangGraph Orchestrator
                          ├── ShipmentDataAgent    (SQLite)
                          ├── WeatherTrafficAgent  (ChromaDB RAG)
                          ├── DroneFeasibilityAgent (Rules)
                          ├── DelayPredictionAgent  (Scoring)
                          ├── MitigationAgent       (LLM)
                          └── GuardrailAgent        (Validation)
```

---

## Setup & Run (4 Steps)

### Step 1 — Install Python dependencies
```bash
# Activate your existing virtual environment first
venv\Scripts\activate

pip install -r requirements.txt
```

### Step 2 — Add your API key to `.env`
Edit `backend/.env` and replace `sk-xxxxx` with your actual key:
```
GENAI_API_KEY=sk-YJj6zrpKBa6uPtgtWrWfcA
GENAI_BASE_URL=https://genailab.tcs.in/v1
GENAI_LLM_MODEL=genailab-maas-gpt-4o
GENAI_EMBEDDING_MODEL=azure/genailab-maas-text-embedding-3-large
```

### Step 3 — Initialize the databases (run once)
```bash
# Generate SQLite shipment data
python backend/data/synthetic_data_generator.py

# Load documents into ChromaDB vector store
python backend/data/vector_store_loader.py
```

### Step 4 — Start both servers

**Terminal 1 — Backend:**
```bash
python backend/main.py
# Runs at http://localhost:8000
# API docs at http://localhost:8000/docs
```

**Terminal 2 — Frontend:**
```bash
cd frontend
npm start
# Runs at http://localhost:3000
```

---

## Tech Stack

| Layer | Technology | Purpose |
|---|---|---|
| Frontend | React.js | Interactive dashboard + chat |
| Backend | FastAPI | REST API server |
| Orchestration | LangGraph | Multi-agent pipeline |
| LLM | GPT-4o (TCS GenAI) | Natural language reasoning |
| Embeddings | Azure text-embedding-3-large | Semantic vector search |
| Vector DB | ChromaDB | Weather/traffic RAG store |
| Structured DB | SQLite | Shipment records |
| Guardrails | Custom agent | Hallucination prevention |

---

## Agent Files

| File | Role |
|---|---|
| `agents/orchestrator_agent.py` | LangGraph graph builder + entry point |
| `agents/shipment_data_agent.py` | SQLite shipment lookup |
| `agents/weather_traffic_agent.py` | ChromaDB RAG retrieval |
| `agents/drone_feasibility_agent.py` | DGCA-based drone viability check |
| `agents/delay_prediction_agent.py` | Risk score computation (0-100) |
| `agents/mitigation_agent.py` | LLM-generated contingency plan |
| `agents/guardrail_agent.py` | Response validation + anti-hallucination |
