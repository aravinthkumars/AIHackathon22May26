# ============================================================
# delay_prediction_agent.py
# PURPOSE: Calculates a delay risk score (0-100%) for a
#          shipment by combining structured DB data, RAG
#          context, and domain rules.
#
# WHY RULE-BASED + AI: Pure LLM scoring is unreliable for
#          quantitative predictions (hallucination risk). We
#          use deterministic rules on structured data to
#          compute a base score, then let the LLM explain
#          it in natural language. This is the Guardrail-
#          friendly approach.
#
# OUTPUT: risk_score (0-100), risk_label (LOW/MEDIUM/HIGH/CRITICAL),
#         delay_factors (list of contributing factors)
# ============================================================


# ============================================================
# RISK SCORING WEIGHTS
# Each factor contributes a certain number of points to the
# overall delay risk score (max = 100)
# ============================================================

RISK_WEIGHTS = {
    "weather_flag": 25,           # Adverse weather detected
    "traffic_flag": 20,           # Traffic congestion on route
    "status_delayed": 30,         # Already in DELAYED status
    "status_at_hub": 10,          # Sitting at hub (potential bottleneck)
    "long_distance": 15,          # Distance > 1000 km increases risk
    "heavy_weight": 10,           # Weight > 200 kg slows logistics
    "mode_road_long": 20,         # Road delivery over 500 km is risky
    "carrier_low_reliability": 5, # Certain carriers have higher delay rates
    "drone_adverse_weather": 15,  # Drone-specific weather risk
}

# Carriers with historically lower on-time performance (simulated)
LOW_RELIABILITY_CARRIERS = ["DTDC", "Ekart"]


# ============================================================
# FUNCTION: Compute delay risk score
# ============================================================

def compute_risk_score(shipment_data: dict, rag_context: str) -> dict:
    """
    Computes a numeric delay risk score based on multiple factors.

    shipment_data: dict from ShipmentDataAgent
    rag_context: string from WeatherTrafficAgent (RAG docs)
    Returns: dict with risk_score, risk_label, delay_factors, explanation
    """

    if not shipment_data:
        return {
            "risk_score": 0,
            "risk_label": "UNKNOWN",
            "delay_factors": [],
            "risk_explanation": "No shipment data to compute risk score."
        }

    score = 0
    delay_factors = []

    # ---- FACTOR 1: Weather flag from database ----
    if shipment_data.get("weather_flag"):
        score += RISK_WEIGHTS["weather_flag"]
        delay_factors.append("⛈️  Adverse weather conditions on route (+25 pts)")

    # ---- FACTOR 2: Traffic flag from database ----
    if shipment_data.get("traffic_flag"):
        score += RISK_WEIGHTS["traffic_flag"]
        delay_factors.append("🚦 Traffic congestion detected on route (+20 pts)")

    # ---- FACTOR 3: Current shipment status ----
    status = shipment_data.get("status", "").upper()
    if status == "DELAYED":
        score += RISK_WEIGHTS["status_delayed"]
        delay_factors.append("⚠️  Shipment already marked as DELAYED (+30 pts)")
    elif status == "AT_HUB":
        score += RISK_WEIGHTS["status_at_hub"]
        delay_factors.append("📦 Shipment is at hub — potential bottleneck delay (+10 pts)")

    # ---- FACTOR 4: Distance risk ----
    distance = int(shipment_data.get("distance_km", 0))
    if distance > 1000:
        score += RISK_WEIGHTS["long_distance"]
        delay_factors.append(f"📏 Long route distance ({distance} km) increases transit risk (+15 pts)")

    # ---- FACTOR 5: Weight risk ----
    weight = float(shipment_data.get("weight_kg", 0))
    if weight > 200:
        score += RISK_WEIGHTS["heavy_weight"]
        delay_factors.append(f"⚖️  Heavy cargo ({weight} kg) may cause handling delays (+10 pts)")

    # ---- FACTOR 6: Road + long distance combination ----
    mode = shipment_data.get("mode", "").upper()
    if mode == "ROAD" and distance > 500:
        score += RISK_WEIGHTS["mode_road_long"]
        delay_factors.append(f"🛣️  Road mode over {distance} km — high exposure to traffic/weather (+20 pts)")

    # ---- FACTOR 7: Carrier reliability ----
    carrier = shipment_data.get("carrier", "")
    if carrier in LOW_RELIABILITY_CARRIERS:
        score += RISK_WEIGHTS["carrier_low_reliability"]
        delay_factors.append(f"📉 Carrier '{carrier}' has below-average on-time performance (+5 pts)")

    # ---- FACTOR 8: RAG context risk signals ----
    # Scan retrieved documents for high-severity keywords
    high_severity_keywords = [
        ("cyclone", 20, "🌀 Cyclone warning in the region (from weather intelligence)"),
        ("flooding", 15, "🌊 Flooding reported on route (from weather intelligence)"),
        ("landslide", 15, "⛰️  Landslide risk on route (from weather intelligence)"),
        ("strike", 15, "🚫 Trucker strike risk in the period (from disruption intelligence)"),
        ("fog", 10, "🌫️  Dense fog affecting visibility and transit (from weather intelligence)"),
        ("congestion", 10, "🚗 Route congestion reported (from traffic intelligence)"),
    ]

    for keyword, points, label in high_severity_keywords:
        if keyword in rag_context.lower():
            score += points
            delay_factors.append(f"{label} (+{points} pts)")

    # ---- Clamp score to 0-100 ----
    score = min(100, max(0, score))

    # ---- Determine risk label ----
    if score >= 75:
        risk_label = "CRITICAL"
    elif score >= 50:
        risk_label = "HIGH"
    elif score >= 25:
        risk_label = "MEDIUM"
    else:
        risk_label = "LOW"

    # ---- Build summary explanation ----
    risk_explanation = f"Delay Risk Score: {score}/100 ({risk_label})\n"
    if delay_factors:
        risk_explanation += "Contributing Factors:\n" + "\n".join(f"  {f}" for f in delay_factors)
    else:
        risk_explanation += "No significant delay risk factors identified."

    return {
        "risk_score": score,
        "risk_label": risk_label,
        "delay_factors": delay_factors,
        "risk_explanation": risk_explanation
    }


# ============================================================
# AGENT MAIN FUNCTION: Called by Orchestrator
# ============================================================

def run_delay_prediction_agent(state: dict) -> dict:
    """
    Main entry point for this agent in the LangGraph pipeline.
    Computes the delay risk score using shipment data and
    RAG context from previous agents.

    state: LangGraph shared state
    Returns: updated state with risk scoring results
    """
    shipment_data = state.get("shipment_data", {})
    rag_context = state.get("rag_context", "")

    print(f"\n📊 [DelayPredictionAgent] Computing delay risk score...")

    # Run the risk computation
    result = compute_risk_score(shipment_data, rag_context)

    print(f"   Risk Score: {result['risk_score']}/100 ({result['risk_label']})")
    print(f"   Factors: {len(result['delay_factors'])} identified")

    # Update the shared LangGraph state
    return {
        **state,
        "risk_score": result["risk_score"],
        "risk_label": result["risk_label"],
        "delay_factors": result["delay_factors"],
        "risk_explanation": result["risk_explanation"]
    }
