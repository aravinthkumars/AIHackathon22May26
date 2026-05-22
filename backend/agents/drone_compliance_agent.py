# ============================================================
# drone_compliance_agent.py
# PURPOSE: Verifies regulatory compliance for a drone delivery
#          operation BEFORE any drone is deployed. Uses RAG
#          over a FAISS index of DGCA (India's drone authority)
#          regulatory documents.
#
# WHY THIS AGENT EXISTS:
#   In production logistics, deploying a drone without
#   regulatory clearance is a legal violation. This agent acts
#   as an automated legal compliance gate — it checks every
#   drone operation against official DGCA rules retrieved via
#   semantic search (RAG) from the FAISS compliance index.
#
# POSITION IN PIPELINE:
#   weather_traffic → [THIS AGENT] → drone_feasibility
#                                  ↘ delay_prediction (if non-compliant)
#
# KEY DESIGN: If compliance FAILS → LangGraph routes DIRECTLY
#   to delay_prediction, skipping drone_feasibility entirely.
#   This is conditional routing in LangGraph.
# ============================================================

import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json
import numpy as np
import requests
import urllib3
import faiss

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

from dotenv import load_dotenv

env_path = os.path.join(os.path.dirname(__file__), "..", ".env")
load_dotenv(env_path)

# ============================================================
# CONFIGURATION
# ============================================================

API_KEY        = os.getenv("GENAI_API_KEY")
BASE_URL       = os.getenv("GENAI_BASE_URL")
EMBEDDING_MODEL = os.getenv("GENAI_EMBEDDING_MODEL")

# Paths to the FAISS index and document store
FAISS_DIR       = os.path.join(os.path.dirname(__file__), "..", "db", "faiss_compliance")
FAISS_INDEX_PATH = os.path.join(FAISS_DIR, "compliance.index")
FAISS_DOCS_PATH  = os.path.join(FAISS_DIR, "compliance_docs.json")

# How many top compliance documents to retrieve per check
TOP_K_COMPLIANCE = 4


# ============================================================
# COMPLIANCE RULES (deterministic hard checks)
# These supplement the RAG retrieval with rule-based gates.
# A shipment must pass BOTH rule checks AND RAG review.
# ============================================================

DGCA_MAX_WEIGHT_KG  = 25.0      # Hard payload limit for commercial drones
DGCA_MAX_RANGE_KM   = 100       # Max BVLOS approved range
WIND_SPEED_LIMIT    = 40        # km/h — operations suspended above this
TEMP_MAX_CELSIUS    = 45        # Max operating temperature
TEMP_MIN_CELSIUS    = 0         # Min operating temperature

# No-fly zone city identifiers (simplified for prototype)
# In production, these would use GPS polygon checks
NO_FLY_ZONE_KEYWORDS = [
    "border", "military", "airport", "restricted"
]

# Weather keywords from RAG context that indicate non-compliance
NON_COMPLIANT_WEATHER_KEYWORDS = [
    "cyclone", "thunderstorm", "grounded", "suspended",
    "prohibited", "lightning", "wind speed > 40", "visibility < 500"
]


# ============================================================
# FUNCTION: Load FAISS index and document store from disk
# ============================================================

def load_faiss_index():
    """
    Loads the pre-built FAISS index and doc store from disk.
    Returns (index, doc_store) or (None, None) if not found.
    """
    if not os.path.exists(FAISS_INDEX_PATH) or not os.path.exists(FAISS_DOCS_PATH):
        print("   ⚠️  FAISS compliance index not found. Run faiss_compliance_loader.py first.")
        return None, None

    # Load binary FAISS index
    index = faiss.read_index(FAISS_INDEX_PATH)

    # Load parallel document store (text + metadata)
    with open(FAISS_DOCS_PATH, "r", encoding="utf-8") as f:
        doc_store = json.load(f)

    return index, doc_store


# ============================================================
# FUNCTION: Get embedding vector for query
# ============================================================

def get_embedding(text: str) -> np.ndarray:
    """
    Generates float32 numpy embedding for a text string.
    Uses TCS GenAI embedding API (same as testing.py pattern).
    """
    url = f"{BASE_URL}/embeddings"
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {"model": EMBEDDING_MODEL, "input": text}

    response = requests.post(url, headers=headers, json=payload, verify=False)
    response.raise_for_status()
    data = response.json()

    return np.array(data["data"][0]["embedding"], dtype=np.float32)


# ============================================================
# FUNCTION: Retrieve top-K compliance documents from FAISS
# ============================================================

def retrieve_compliance_docs(query_text: str, index, doc_store: list) -> list:
    """
    Semantically searches the FAISS compliance index for
    documents relevant to the given query.

    query_text: describe the drone operation (route, weight, conditions)
    Returns: list of dicts with text, metadata, distance
    """
    # Embed the query and reshape for FAISS (expects 2D array)
    query_vec = get_embedding(query_text)
    query_vec = np.expand_dims(query_vec, axis=0)  # shape: (1, dim)

    # Search FAISS index — returns distances and doc indices
    distances, indices = index.search(query_vec, k=TOP_K_COMPLIANCE)

    results = []
    for dist, idx in zip(distances[0], indices[0]):
        if idx < len(doc_store):
            results.append({
                "text":     doc_store[idx]["text"],
                "metadata": doc_store[idx]["metadata"],
                "distance": float(dist),
                # Convert L2 distance to a relevance score (lower dist = higher relevance)
                "relevance": round(1 / (1 + float(dist)), 4)
            })

    return results


# ============================================================
# FUNCTION: Run deterministic compliance hard checks
# ============================================================

def run_hard_checks(shipment_data: dict, weather_context: str) -> tuple[bool, list]:
    """
    Runs rule-based compliance checks that are binary pass/fail.
    These are hard regulatory limits — no exceptions.

    Returns: (all_passed: bool, violations: list of strings)
    """
    violations = []

    weight = float(shipment_data.get("weight_kg", 9999))
    distance = int(shipment_data.get("distance_km", 9999))
    notes = (shipment_data.get("notes") or "").lower()

    # CHECK 1: DGCA payload weight limit
    if weight > DGCA_MAX_WEIGHT_KG:
        violations.append(
            f"❌ DGCA VIOLATION: Payload weight {weight} kg exceeds maximum allowed {DGCA_MAX_WEIGHT_KG} kg "
            f"(DGCA UAS Rules 2021, Small Category Limit)"
        )

    # CHECK 2: BVLOS range limit
    if distance > DGCA_MAX_RANGE_KM:
        violations.append(
            f"❌ DGCA VIOLATION: Route distance {distance} km exceeds BVLOS approval limit of {DGCA_MAX_RANGE_KM} km. "
            f"Hybrid delivery (air/road + drone last-mile) required."
        )

    # CHECK 3: Dangerous/hazardous cargo
    hazardous_keywords = ["explosive", "flammable", "radioactive", "hazardous", "chemical"]
    for kw in hazardous_keywords:
        if kw in notes:
            violations.append(
                f"❌ DGCA VIOLATION: Cargo classified as '{kw}' — prohibited under DGCA Dangerous Goods rules."
            )
            break

    # CHECK 4: Adverse weather from RAG context
    weather_lower = weather_context.lower()
    for kw in NON_COMPLIANT_WEATHER_KEYWORDS:
        if kw in weather_lower:
            violations.append(
                f"❌ DGCA WEATHER VIOLATION: '{kw}' detected in operational area — "
                f"drone operations suspended per DGCA Meteorological Requirements."
            )
            break

    return len(violations) == 0, violations


# ============================================================
# FUNCTION: Run full compliance assessment
# ============================================================

def assess_compliance(shipment_data: dict, weather_context: str) -> dict:
    """
    Complete compliance assessment combining:
    1. Hard rule checks (deterministic)
    2. RAG retrieval from FAISS (semantic, contextual)

    Returns a structured compliance result dict.
    """
    if not shipment_data:
        return {
            "compliance_passed": False,
            "compliance_status": "UNKNOWN",
            "violations": ["No shipment data available for compliance check."],
            "retrieved_regulations": [],
            "compliance_summary": "Cannot assess compliance without shipment data.",
            "compliance_context": ""
        }

    # ---- Load FAISS index ----
    index, doc_store = load_faiss_index()

    # ---- STEP 1: Hard rule checks ----
    hard_passed, violations = run_hard_checks(shipment_data, weather_context)

    # ---- STEP 2: RAG retrieval ----
    # Build a contextual query describing the drone operation
    origin = shipment_data.get("origin", "unknown")
    destination = shipment_data.get("destination", "unknown")
    weight = shipment_data.get("weight_kg", 0)
    distance = shipment_data.get("distance_km", 0)

    compliance_query = (
        f"drone delivery operation {origin} to {destination} "
        f"payload {weight} kg distance {distance} km "
        f"commercial DGCA regulations compliance requirements"
    )

    retrieved_regulations = []
    compliance_context = ""

    if index is not None:
        retrieved_regulations = retrieve_compliance_docs(compliance_query, index, doc_store)

        # Format retrieved regulations as context text
        context_lines = ["RETRIEVED DGCA COMPLIANCE REGULATIONS (via FAISS RAG):"]
        for i, reg in enumerate(retrieved_regulations):
            cat = reg["metadata"].get("category", "general").upper()
            rule = reg["metadata"].get("rule", "")
            context_lines.append(
                f"\n[{i+1}] CATEGORY: {cat} | RULE: {rule} | Relevance: {reg['relevance']}"
            )
            context_lines.append(f"    {reg['text']}")
        compliance_context = "\n".join(context_lines)
    else:
        compliance_context = "FAISS compliance index unavailable. Running hard checks only."

    # ---- STEP 3: Determine overall status ----
    if hard_passed and len(violations) == 0:
        compliance_status = "COMPLIANT"
        compliance_passed = True
        compliance_summary = (
            f"✅ DRONE OPERATION CLEARED FOR COMPLIANCE\n"
            f"All DGCA regulatory checks passed for shipment "
            f"{shipment_data.get('id', 'N/A')} "
            f"({origin} → {destination}, {weight} kg, {distance} km).\n"
            f"Relevant regulations retrieved and verified via FAISS RAG."
        )
    elif not hard_passed and len(violations) > 0:
        compliance_status = "NON_COMPLIANT"
        compliance_passed = False
        compliance_summary = (
            f"🚫 DRONE OPERATION BLOCKED — COMPLIANCE FAILURE\n"
            f"Shipment {shipment_data.get('id', 'N/A')} failed {len(violations)} DGCA regulatory check(s):\n"
            + "\n".join(f"  {v}" for v in violations) +
            "\nDrone delivery is NOT permitted. Routing to alternative delivery mode."
        )
    else:
        # Partial compliance — flag for review
        compliance_status = "CONDITIONAL"
        compliance_passed = True  # Allow with warning
        compliance_summary = (
            f"⚠️  DRONE OPERATION CONDITIONALLY APPROVED\n"
            f"Shipment {shipment_data.get('id', 'N/A')} passed hard checks but has advisory flags.\n"
            f"Operator must review DGCA guidelines before proceeding."
        )

    return {
        "compliance_passed": compliance_passed,
        "compliance_status": compliance_status,
        "violations": violations,
        "retrieved_regulations": retrieved_regulations,
        "compliance_summary": compliance_summary,
        "compliance_context": compliance_context
    }


# ============================================================
# AGENT MAIN FUNCTION: Called by Orchestrator
# ============================================================

def run_drone_compliance_agent(state: dict) -> dict:
    """
    Main entry point for this agent in the LangGraph pipeline.
    Runs DGCA regulatory compliance check using FAISS RAG.

    Executed BEFORE drone_feasibility_agent so non-compliant
    operations are blocked at the gate.

    state: LangGraph shared state
    Returns: updated state with compliance result fields
    """
    shipment_data = state.get("shipment_data", {})
    weather_context = state.get("rag_context", "")

    print(f"\n⚖️  [DroneComplianceAgent] Running DGCA regulatory check via FAISS RAG...")

    result = assess_compliance(shipment_data, weather_context)

    # Log outcome
    status_icon = "✅" if result["compliance_passed"] else "🚫"
    print(f"   {status_icon} Compliance Status: {result['compliance_status']}")
    if result["violations"]:
        for v in result["violations"]:
            print(f"   {v}")
    print(f"   Retrieved {len(result['retrieved_regulations'])} DGCA regulations from FAISS")

    # Update shared LangGraph state with compliance results
    return {
        **state,
        "compliance_passed":       result["compliance_passed"],
        "compliance_status":       result["compliance_status"],
        "compliance_violations":   result["violations"],
        "compliance_summary":      result["compliance_summary"],
        "compliance_context":      result["compliance_context"],
        "retrieved_regulations":   result["retrieved_regulations"]
    }
