# ============================================================
# orchestrator_agent.py
# PURPOSE: The top-level "brain" of the multi-agent system.
#          Uses LangGraph to define the agent pipeline as a
#          directed state graph, routing user queries through
#          all specialist agents in the correct order.
#
# WHY LANGGRAPH: LangGraph models the agent pipeline as a DAG
#          (Directed Acyclic Graph). Each node is an agent.
#          State flows between agents. This is far more
#          controllable than LangChain's AgentExecutor — we
#          decide exactly which agents run and when.
#
# FLOW:
#   User Query
#       → Shipment Data Agent     (structured DB lookup)
#       → Weather/Traffic Agent   (RAG ChromaDB search)
#       → Drone Compliance Agent  (FAISS RAG — DGCA check) ← NEW
#           ├─ COMPLIANT   → Drone Feasibility Agent
#           └─ NON_COMPLIANT → Delay Prediction Agent (skip drone)
#       → Delay Prediction Agent  (risk scoring)
#       → Mitigation Agent        (LLM-driven plan)
#       → Response Assembler      (builds final prompt)
#       → Guardrail Agent         (validates output)
#       → Final Response
# ============================================================

import os
import httpx
import urllib3
from typing import TypedDict, List, Any

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

from dotenv import load_dotenv

# LangGraph: StateGraph is the core class for building agent pipelines
from langgraph.graph import StateGraph, END

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

# Import all specialist agents
from agents.shipment_data_agent import run_shipment_data_agent
from agents.weather_traffic_agent import run_weather_traffic_agent
from agents.drone_compliance_agent import run_drone_compliance_agent
from agents.drone_feasibility_agent import run_drone_feasibility_agent
from agents.delay_prediction_agent import run_delay_prediction_agent
from agents.mitigation_agent import run_mitigation_agent
from agents.guardrail_agent import run_guardrail_agent

# Load .env from parent directory
env_path = os.path.join(os.path.dirname(__file__), "..", ".env")
load_dotenv(env_path)

# ============================================================
# LLM INITIALIZATION (for final response assembly)
# ============================================================

API_KEY = os.getenv("GENAI_API_KEY")
BASE_URL = os.getenv("GENAI_BASE_URL")
LLM_MODEL = os.getenv("GENAI_LLM_MODEL")

http_client = httpx.Client(verify=False)

llm = ChatOpenAI(
    base_url=BASE_URL,
    model=LLM_MODEL,
    api_key=API_KEY,
    http_client=http_client,
    temperature=0.4
)


# ============================================================
# LANGGRAPH STATE DEFINITION
# TypedDict defines the shared state schema passed between agents.
# Every agent reads from and writes to this shared state object.
# Think of it as a "clipboard" that all agents can see and update.
# ============================================================

class AgentState(TypedDict):
    # Input
    query: str                          # Original user question

    # ShipmentDataAgent outputs
    shipment_context: str               # Formatted shipment text
    shipment_data: dict                 # Raw shipment dict from SQLite

    # WeatherIntelligenceAgent outputs (Weather MCP + ChromaDB RAG)
    rag_context: str                    # RAG retrieved context text
    retrieved_docs: List[Any]           # List of retrieved ChromaDB docs
    live_weather: dict                  # MCP-style live weather observations
    weather_mcp_summary: str            # Human-readable live weather summary

    # DroneComplianceAgent outputs (FAISS RAG — DGCA check)
    compliance_passed: bool             # True if drone op is legally permitted
    compliance_status: str              # COMPLIANT / NON_COMPLIANT / CONDITIONAL
    compliance_violations: List[str]    # List of DGCA violations if any
    compliance_summary: str             # Human-readable compliance verdict
    compliance_context: str             # Retrieved FAISS regulation text
    retrieved_regulations: List[Any]    # FAISS retrieved compliance docs

    # DroneFeasibilityAgent outputs
    drone_model: str                    # PURE_DRONE / HYBRID / TRADITIONAL
    drone_feasible: bool                # True if drone is viable
    drone_score: int                    # 0-100 feasibility score
    drone_explanation: str              # Human-readable explanation
    drone_recommendation: str          # Actionable recommendation text

    # DelayPredictionAgent outputs
    risk_score: int                     # 0-100 delay risk score
    risk_label: str                     # LOW / MEDIUM / HIGH / CRITICAL
    delay_factors: List[str]            # List of contributing factors
    risk_explanation: str               # Formatted risk summary

    # MitigationAgent outputs
    mitigation_plan: str                # LLM-generated mitigation plan

    # Final response
    final_response: str                 # Complete response to user

    # GuardrailAgent outputs
    guardrail_passed: bool              # True if guardrails passed
    guardrail_issues: List[str]         # List of detected issues
    guardrail_notes: str                # Summary of checks performed


# ============================================================
# RESPONSE ASSEMBLER NODE
# Combines all agent outputs into a single enriched prompt
# and calls the LLM for the final natural-language response
# ============================================================

RESPONSE_SYSTEM_PROMPT = """You are an intelligent AI assistant for a futuristic drone-first 
logistics platform. You help logistics planners understand shipment risks and take action.

Your response must be:
- Concise but complete (structured with sections)
- Data-driven (reference the actual shipment details provided)
- Action-oriented (always end with clear next steps)
- Professional logistics language mixed with clear explanations

Always structure your response as:
1. Shipment Status Summary
2. Delay Risk Assessment  
3. Drone Delivery Recommendation
4. Mitigation Actions
5. Predicted Outcome
"""

def response_assembler_node(state: AgentState) -> AgentState:
    """
    Assembles all context from previous agents into a single,
    rich prompt and invokes the LLM for the final user response.

    This is the core of the RAG pattern:
    User Query + Structured DB Context + Vector DB Context → LLM → Answer
    """
    print(f"\n🤖 [ResponseAssembler] Building final LLM prompt...")

    query = state.get("query", "")

    # Build the comprehensive context from all agent outputs
    full_context = f"""
USER QUERY: {query}

{state.get('shipment_context', '')}

{state.get('rag_context', '')}

DRONE FEASIBILITY ANALYSIS:
- Recommended Model: {state.get('drone_model', 'N/A')}
- Feasibility Score: {state.get('drone_score', 0)}/100
{state.get('drone_explanation', '')}
{state.get('drone_recommendation', '')}

DELAY RISK ASSESSMENT:
{state.get('risk_explanation', '')}

MITIGATION PLAN:
{state.get('mitigation_plan', '')}

Based on ALL the above information, provide a comprehensive, helpful response to the user's query.
"""

    try:
        messages = [
            SystemMessage(content=RESPONSE_SYSTEM_PROMPT),
            HumanMessage(content=full_context)
        ]
        response = llm.invoke(messages)
        final_response = response.content
        print(f"   ✅ LLM response generated ({len(final_response)} chars)")

    except Exception as e:
        print(f"   ❌ LLM error: {str(e)}")
        # Fallback: use the pre-built mitigation plan directly
        final_response = f"""
## Shipment Analysis Results

**{state.get('shipment_context', 'No shipment data.')}**

### Risk Assessment
{state.get('risk_explanation', 'No risk data.')}

### Drone Recommendation
{state.get('drone_recommendation', 'No drone assessment.')}

### Mitigation Plan
{state.get('mitigation_plan', 'No mitigation plan.')}
"""

    return {**state, "final_response": final_response}


# ============================================================
# BUILD THE LANGGRAPH PIPELINE
# ============================================================

def build_agent_graph() -> StateGraph:
    """
    Constructs the LangGraph StateGraph with all agents as nodes.

    GRAPH STRUCTURE:
    shipment_data → weather_traffic → drone_feasibility
                                           ↓
                                   delay_prediction
                                           ↓
                                    mitigation
                                           ↓
                                  response_assembler
                                           ↓
                                      guardrail
                                           ↓
                                          END
    """

    # Create the graph with our AgentState as the shared state type
    graph = StateGraph(AgentState)

    # ---- ADD NODES ----
    # Each node is an agent function that receives state and returns updated state
    graph.add_node("shipment_data", run_shipment_data_agent)
    graph.add_node("weather_traffic", run_weather_traffic_agent)
    graph.add_node("drone_compliance", run_drone_compliance_agent)   # NEW: FAISS RAG compliance gate
    graph.add_node("drone_feasibility", run_drone_feasibility_agent)
    graph.add_node("delay_prediction", run_delay_prediction_agent)
    graph.add_node("mitigation", run_mitigation_agent)
    graph.add_node("response_assembler", response_assembler_node)
    graph.add_node("guardrail", run_guardrail_agent)

    # ---- ADD EDGES (execution order) ----
    graph.set_entry_point("shipment_data")

    graph.add_edge("shipment_data", "weather_traffic")

    # After weather_traffic → compliance check (always)
    graph.add_edge("weather_traffic", "drone_compliance")

    # CONDITIONAL ROUTING after compliance:
    # If COMPLIANT  → run drone_feasibility (full drone assessment)
    # If FAILED     → skip drone, go straight to delay_prediction
    def route_after_compliance(state: AgentState) -> str:
        """
        LangGraph conditional edge function.
        Reads compliance result from state and decides next node.
        COMPLIANT/CONDITIONAL → drone_feasibility
        NON_COMPLIANT         → delay_prediction (drone blocked)
        """
        if state.get("compliance_passed", True):
            print("   ➡️  Routing: compliance PASSED → drone_feasibility")
            return "drone_feasibility"
        else:
            print("   ➡️  Routing: compliance FAILED → delay_prediction (drone blocked)")
            return "delay_prediction"

    graph.add_conditional_edges(
        "drone_compliance",         # source node
        route_after_compliance,     # routing function
        {
            "drone_feasibility": "drone_feasibility",
            "delay_prediction":  "delay_prediction"
        }
    )

    # After drone_feasibility → always delay_prediction
    graph.add_edge("drone_feasibility", "delay_prediction")
    graph.add_edge("delay_prediction", "mitigation")
    graph.add_edge("mitigation", "response_assembler")
    graph.add_edge("response_assembler", "guardrail")

    # END: guardrail is the final node before returning to caller
    graph.add_edge("guardrail", END)

    # Compile the graph into a runnable pipeline
    return graph.compile()


# ============================================================
# MAIN ORCHESTRATOR FUNCTION (called by FastAPI)
# ============================================================

# Build the graph once at module load time (reused for all requests)
_agent_graph = None

def get_agent_graph():
    """Returns the compiled agent graph (lazy initialization)."""
    global _agent_graph
    if _agent_graph is None:
        print("🔧 Building LangGraph agent pipeline...")
        _agent_graph = build_agent_graph()
        print("✅ Agent pipeline ready.")
    return _agent_graph


def run_orchestrator(query: str) -> dict:
    """
    Main entry point called by the FastAPI backend.
    Runs the full multi-agent pipeline for a user query.

    query: user's natural language question
    Returns: dict with final_response and all intermediate results
    """
    print(f"\n{'='*60}")
    print(f"🎯 ORCHESTRATOR: Processing query")
    print(f"   Query: '{query[:100]}'")
    print(f"{'='*60}")

    # Initialize the state with the user's query
    # All other fields start empty and get filled by agents
    initial_state: AgentState = {
        "query": query,
        "shipment_context": "",
        "shipment_data": {},
        "rag_context": "",
        "retrieved_docs": [],
        "live_weather": {},
        "weather_mcp_summary": "",
        "drone_model": "",
        "drone_feasible": False,
        "drone_score": 0,
        "drone_explanation": "",
        "drone_recommendation": "",
        "compliance_passed": False,
        "compliance_status": "UNKNOWN",
        "compliance_violations": [],
        "compliance_summary": "",
        "compliance_context": "",
        "retrieved_regulations": [],
        "risk_score": 0,
        "risk_label": "LOW",
        "delay_factors": [],
        "risk_explanation": "",
        "mitigation_plan": "",
        "final_response": "",
        "guardrail_passed": False,
        "guardrail_issues": [],
        "guardrail_notes": ""
    }

    # Run the compiled LangGraph pipeline
    graph = get_agent_graph()
    final_state = graph.invoke(initial_state)

    print(f"\n✅ ORCHESTRATOR: Pipeline complete")
    print(f"   Risk Score: {final_state.get('risk_score', 0)}/100 ({final_state.get('risk_label', 'N/A')})")
    print(f"   Drone Model: {final_state.get('drone_model', 'N/A')}")
    print(f"   Guardrails: {'PASSED ✅' if final_state.get('guardrail_passed') else 'FLAGGED ⚠️'}")

    # Return a structured response dict for the FastAPI endpoint
    return {
        "response": final_state.get("final_response", ""),
        "risk_score": final_state.get("risk_score", 0),
        "risk_label": final_state.get("risk_label", "LOW"),
        "delay_factors": final_state.get("delay_factors", []),
        "live_weather": final_state.get("live_weather", {}),
        "weather_mcp_summary": final_state.get("weather_mcp_summary", ""),
        "drone_model": final_state.get("drone_model", "UNKNOWN"),
        "drone_feasible": final_state.get("drone_feasible", False),
        "drone_score": final_state.get("drone_score", 0),
        "drone_recommendation": final_state.get("drone_recommendation", ""),
        "compliance_passed": final_state.get("compliance_passed", False),
        "compliance_status": final_state.get("compliance_status", "UNKNOWN"),
        "compliance_violations": final_state.get("compliance_violations", []),
        "compliance_summary": final_state.get("compliance_summary", ""),
        "mitigation_plan": final_state.get("mitigation_plan", ""),
        "guardrail_passed": final_state.get("guardrail_passed", False),
        "guardrail_issues": final_state.get("guardrail_issues", []),
        "shipment_data": final_state.get("shipment_data", {})
    }
