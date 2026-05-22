# ============================================================
# mitigation_agent.py
# PURPOSE: Generates actionable contingency plans when
#          a shipment has elevated delay risk.
#
# WHY SEPARATE AGENT: Mitigation strategy is a creative,
#          context-aware decision that benefits from LLM
#          reasoning. Separating it keeps the delay prediction
#          deterministic while letting the LLM handle the
#          "what should we do?" reasoning part.
#
# OUTPUT: A structured mitigation plan with specific actions,
#         alternative routes, and estimated time savings.
# ============================================================

import os
import httpx
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

# Load .env from parent directory
env_path = os.path.join(os.path.dirname(__file__), "..", ".env")
load_dotenv(env_path)

# ============================================================
# LLM INITIALIZATION
# Same pattern as testing.py — using TCS GenAI Lab endpoint
# ============================================================

API_KEY = os.getenv("GENAI_API_KEY")
BASE_URL = os.getenv("GENAI_BASE_URL")
LLM_MODEL = os.getenv("GENAI_LLM_MODEL")

# httpx client with SSL verification disabled for TCS endpoint
http_client = httpx.Client(verify=False)

# Initialize LangChain LLM connected to TCS GenAI
llm = ChatOpenAI(
    base_url=BASE_URL,
    model=LLM_MODEL,
    api_key=API_KEY,
    http_client=http_client,
    temperature=0.3   # Lower temperature = more consistent, factual responses
)


# ============================================================
# SYSTEM PROMPT for Mitigation Agent
# ============================================================

MITIGATION_SYSTEM_PROMPT = """You are an expert logistics operations manager and AI assistant 
specializing in supply chain optimization. Your role is to analyze shipment delay risks and 
provide concrete, actionable mitigation strategies.

Focus on:
1. Specific rerouting recommendations (mode changes: road → air → drone)
2. Drone delivery viability as primary mitigation for urban last-mile
3. Alternative carriers or routes if applicable
4. Time and cost impact estimates
5. Priority actions (immediate vs. planned)

Be specific, practical, and quantify improvements where possible.
Format your response as a structured mitigation plan."""


# ============================================================
# FUNCTION: Generate mitigation plan via LLM
# ============================================================

def generate_mitigation_plan(
    shipment_data: dict,
    risk_score: int,
    risk_label: str,
    delay_factors: list,
    rag_context: str,
    drone_model: str,
    drone_recommendation: str
) -> str:
    """
    Uses the LLM to generate a detailed mitigation plan.
    All context is injected from previous agents — this is RAG in action.

    Returns: mitigation plan string
    """

    # Build the human message with all context from previous agents
    # This is the "enriched prompt" principle from RAG architecture
    shipment_summary = ""
    if shipment_data:
        shipment_summary = f"""
SHIPMENT INFORMATION:
- ID: {shipment_data.get('id', 'N/A')}
- Route: {shipment_data.get('origin', 'N/A')} → {shipment_data.get('destination', 'N/A')}
- Current Mode: {shipment_data.get('mode', 'N/A')}
- Carrier: {shipment_data.get('carrier', 'N/A')}
- Weight: {shipment_data.get('weight_kg', 'N/A')} kg
- Distance: {shipment_data.get('distance_km', 'N/A')} km
- Current Status: {shipment_data.get('status', 'N/A')}
"""

    factors_text = "\n".join(f"  - {f}" for f in delay_factors) if delay_factors else "  None identified"

    human_message = f"""
{shipment_summary}

DELAY RISK ASSESSMENT:
- Risk Score: {risk_score}/100
- Risk Level: {risk_label}
- Delay Factors:
{factors_text}

DRONE DELIVERY ASSESSMENT:
- Recommended Drone Model: {drone_model}
- Drone Recommendation: {drone_recommendation}

RELEVANT WEATHER & TRAFFIC INTELLIGENCE:
{rag_context[:1500]}

Based on all the above information, provide a detailed mitigation plan with:
1. IMMEDIATE ACTIONS (next 2 hours)
2. ALTERNATIVE ROUTE/MODE RECOMMENDATION
3. DRONE DEPLOYMENT PLAN (if applicable)
4. ESTIMATED TIME SAVINGS
5. COST IMPACT SUMMARY
"""

    print(f"   Calling LLM for mitigation plan...")

    try:
        # Invoke the LLM with system + human messages
        messages = [
            SystemMessage(content=MITIGATION_SYSTEM_PROMPT),
            HumanMessage(content=human_message)
        ]
        response = llm.invoke(messages)
        return response.content

    except Exception as e:
        print(f"❌ LLM call failed in MitigationAgent: {str(e)}")
        # Fallback: rule-based mitigation if LLM fails
        return generate_rule_based_mitigation(shipment_data, risk_label, drone_model, drone_recommendation)


# ============================================================
# FALLBACK: Rule-based mitigation (if LLM is unavailable)
# ============================================================

def generate_rule_based_mitigation(
    shipment_data: dict,
    risk_label: str,
    drone_model: str,
    drone_recommendation: str
) -> str:
    """
    Generates a template-based mitigation plan without LLM.
    Used as fallback if the LLM API is unavailable.
    """
    origin = shipment_data.get("origin", "Origin")
    destination = shipment_data.get("destination", "Destination")
    mode = shipment_data.get("mode", "ROAD")

    plan = f"""MITIGATION PLAN (Automated)
=================================

RISK LEVEL: {risk_label}

1. IMMEDIATE ACTIONS:
   - Flag shipment for manual review by operations team
   - Notify customer of potential delay with revised ETA
   - Check carrier status dashboard for live updates

2. ALTERNATIVE ROUTE RECOMMENDATION:
   - Current: {mode} from {origin} to {destination}
   - Alternative: Air freight recommended for HIGH/CRITICAL risk
   - Backup: Rail freight for non-urgent but bulky shipments

3. DRONE DEPLOYMENT:
   {drone_recommendation}

4. ESTIMATED TIME SAVINGS:
   - Air freight vs Road: 6-12 hours saved on 1000+ km routes
   - Drone last-mile vs Road last-mile: 2-3 hours saved in metro cities

5. COST IMPACT:
   - Mode upgrade cost varies by carrier
   - Delay penalty avoidance typically offsets upgrade cost for CRITICAL shipments
"""
    return plan


# ============================================================
# AGENT MAIN FUNCTION: Called by Orchestrator
# ============================================================

def run_mitigation_agent(state: dict) -> dict:
    """
    Main entry point for this agent in the LangGraph pipeline.
    Generates an actionable mitigation plan using all context
    accumulated from previous agents.

    state: LangGraph shared state (all previous agent outputs)
    Returns: updated state with mitigation_plan added
    """
    print(f"\n🛡️  [MitigationAgent] Generating mitigation plan...")

    risk_score = state.get("risk_score", 0)
    risk_label = state.get("risk_label", "LOW")

    # Only generate detailed mitigation for MEDIUM or higher risk
    # LOW risk shipments get a simple "no action needed" response
    if risk_score < 25:
        mitigation_plan = "✅ Shipment is on track with LOW risk. No mitigation action required at this time."
        print("   Risk is LOW — no mitigation needed.")
    else:
        mitigation_plan = generate_mitigation_plan(
            shipment_data=state.get("shipment_data", {}),
            risk_score=risk_score,
            risk_label=risk_label,
            delay_factors=state.get("delay_factors", []),
            rag_context=state.get("rag_context", ""),
            drone_model=state.get("drone_model", "UNKNOWN"),
            drone_recommendation=state.get("drone_recommendation", "")
        )
        print(f"   ✅ Mitigation plan generated ({len(mitigation_plan)} chars)")

    # Update the shared LangGraph state
    return {
        **state,
        "mitigation_plan": mitigation_plan
    }
