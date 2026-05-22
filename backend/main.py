# ============================================================
# main.py
# PURPOSE: FastAPI backend server that exposes REST API
#          endpoints for the React frontend to consume.
#
# WHY FASTAPI: Extremely fast Python web framework with
#          automatic API documentation (Swagger UI at /docs),
#          async support, and built-in data validation via
#          Pydantic models. Industry standard for ML backends.
#
# ENDPOINTS:
#   POST /api/chat       → Main AI query endpoint (runs full agent pipeline)
#   GET  /api/shipments  → Returns all shipments for dashboard
#   GET  /api/shipments/{id} → Returns a single shipment
#   GET  /api/stats      → Dashboard KPI summary
#   GET  /health         → Health check
# ============================================================

import os
import sys
import sqlite3
from typing import Optional

# Add the backend directory to Python path so imports work correctly
sys.path.insert(0, os.path.dirname(__file__))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware  # Allow React frontend to call this API
from pydantic import BaseModel                       # For request/response validation

from dotenv import load_dotenv

# Load environment variables
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

# Import the orchestrator (this is the entry point to the multi-agent system)
from agents.orchestrator_agent import run_orchestrator

# Import data helpers for direct DB queries (dashboard data)
from agents.shipment_data_agent import (
    get_all_shipments_for_dashboard,
    get_shipment_by_id,
    get_shipments
)

# ============================================================
# FASTAPI APP INITIALIZATION
# ============================================================

app = FastAPI(
    title="AI Travel & Logistics Platform",
    description="Drone-first multi-agent AI system for shipment delay prediction and mitigation",
    version="1.0.0"
)

# ============================================================
# CORS CONFIGURATION
# WHY: React runs on localhost:3000, FastAPI on localhost:8000.
#      Without CORS, the browser blocks cross-origin requests.
#      In production, restrict origins to your actual domain.
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000", "http://localhost:3001"],  # React dev server
    allow_credentials=True,
    allow_methods=["*"],   # Allow GET, POST, PUT, DELETE
    allow_headers=["*"],   # Allow all headers including Authorization
)


# ============================================================
# REQUEST / RESPONSE MODELS (Pydantic)
# Pydantic validates that incoming JSON matches the expected
# schema and automatically returns 422 errors if it doesn't.
# ============================================================

class ChatRequest(BaseModel):
    """Request body for the /api/chat endpoint."""
    query: str                           # User's natural language query
    session_id: Optional[str] = None    # Optional session tracking

class ChatResponse(BaseModel):
    """Response body from the /api/chat endpoint."""
    response: str                        # Final AI response text
    risk_score: int                      # 0-100 delay risk score
    risk_label: str                      # LOW/MEDIUM/HIGH/CRITICAL
    delay_factors: list                  # List of risk factors
    live_weather: dict                   # Weather MCP live observations
    weather_mcp_summary: str             # Human-readable live weather summary
    drone_model: str                     # PURE_DRONE/HYBRID/TRADITIONAL
    drone_feasible: bool                 # Whether drone is viable
    drone_score: int                     # 0-100 drone feasibility score
    drone_recommendation: str           # Drone action recommendation
    compliance_passed: bool              # DGCA regulatory compliance result
    compliance_status: str               # COMPLIANT / NON_COMPLIANT / CONDITIONAL
    compliance_violations: list          # List of DGCA violations if any
    compliance_summary: str              # Human-readable compliance verdict
    mitigation_plan: str                 # Full mitigation plan
    guardrail_passed: bool               # Whether guardrails passed
    guardrail_issues: list               # Any guardrail flags
    shipment_data: dict                  # Shipment record if found


# ============================================================
# HEALTH CHECK ENDPOINT
# Used by Docker, load balancers, and monitoring tools
# ============================================================

@app.get("/health")
async def health_check():
    """Simple health check — returns OK if server is running."""
    return {"status": "healthy", "service": "AI Logistics Platform", "version": "1.0.0"}


# ============================================================
# CHAT ENDPOINT — Main AI Pipeline
# ============================================================

@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Main endpoint that runs the full multi-agent AI pipeline.
    Accepts a user query and returns AI analysis with:
    - Natural language response
    - Risk score and label
    - Drone feasibility assessment
    - Mitigation plan
    - Guardrail validation status
    """
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    print(f"\n📨 [API] Received chat request: '{request.query[:80]}'")

    try:
        # Run the full multi-agent orchestrator pipeline
        result = run_orchestrator(request.query)

        return ChatResponse(**result)

    except Exception as e:
        print(f"❌ Error in /api/chat: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Agent pipeline error: {str(e)}"
        )


# ============================================================
# SHIPMENTS ENDPOINT — Dashboard Data
# ============================================================

@app.get("/api/shipments")
async def get_all_shipments(
    status: Optional[str] = None,
    risk_level: Optional[str] = None,
    limit: int = 50
):
    """
    Returns shipment records for the dashboard table.
    Supports optional filters: status, risk_level
    """
    try:
        if status or risk_level:
            shipments = get_shipments(status=status, risk_level=risk_level, limit=limit)
        else:
            shipments = get_all_shipments_for_dashboard(limit=limit)

        return {"shipments": shipments, "count": len(shipments)}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/shipments/{shipment_id}")
async def get_shipment(shipment_id: str):
    """
    Returns details for a single shipment by ID.
    """
    shipment = get_shipment_by_id(shipment_id.upper())
    if not shipment:
        raise HTTPException(status_code=404, detail=f"Shipment {shipment_id} not found")
    return shipment


# ============================================================
# STATS ENDPOINT — Dashboard KPIs
# ============================================================

@app.get("/api/stats")
async def get_stats():
    """
    Returns aggregated KPIs for the dashboard overview cards:
    - Total shipments
    - Delayed count
    - High/critical risk count
    - Drone eligible count
    - Average risk score
    """
    DB_PATH = os.path.join(os.path.dirname(__file__), "db", "shipments.db")

    try:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        # Total shipments
        cursor.execute("SELECT COUNT(*) as total FROM shipments")
        total = cursor.fetchone()["total"]

        # Delayed shipments
        cursor.execute("SELECT COUNT(*) as cnt FROM shipments WHERE status = 'DELAYED'")
        delayed = cursor.fetchone()["cnt"]

        # High + Critical risk
        cursor.execute("SELECT COUNT(*) as cnt FROM shipments WHERE risk_level IN ('HIGH', 'CRITICAL')")
        high_risk = cursor.fetchone()["cnt"]

        # Drone eligible
        cursor.execute("SELECT COUNT(*) as cnt FROM shipments WHERE drone_eligible = 1")
        drone_eligible = cursor.fetchone()["cnt"]

        # In transit
        cursor.execute("SELECT COUNT(*) as cnt FROM shipments WHERE status = 'IN_TRANSIT'")
        in_transit = cursor.fetchone()["cnt"]

        # Risk distribution
        cursor.execute("SELECT risk_level, COUNT(*) as cnt FROM shipments GROUP BY risk_level")
        risk_dist = {row["risk_level"]: row["cnt"] for row in cursor.fetchall()}

        # Mode distribution
        cursor.execute("SELECT mode, COUNT(*) as cnt FROM shipments GROUP BY mode")
        mode_dist = {row["mode"]: row["cnt"] for row in cursor.fetchall()}

        conn.close()

        return {
            "total_shipments": total,
            "delayed_shipments": delayed,
            "high_risk_shipments": high_risk,
            "drone_eligible": drone_eligible,
            "in_transit": in_transit,
            "risk_distribution": risk_dist,
            "mode_distribution": mode_dist,
            "on_time_percentage": round(((total - delayed) / total * 100), 1) if total > 0 else 0
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    import uvicorn
    print("🚀 Starting AI Logistics Platform Backend...")
    print("📖 API Docs available at: http://localhost:8000/docs")
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8001,
        reload=True   # Auto-reload on code changes (development mode)
    )
