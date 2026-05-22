# ============================================================
# drone_feasibility_agent.py
# PURPOSE: Evaluates whether drone delivery is viable for a
#          given shipment, considering weight, distance,
#          weather conditions, and DGCA regulations.
#
# WHY SEPARATE AGENT: Drone feasibility is a domain-specific
#          decision tree that requires its own logic. Keeping
#          it separate follows Single Responsibility Principle
#          and makes it easy to upgrade independently.
#
# OUTPUT: Drone feasibility score + recommended delivery model
#         (PURE_DRONE, HYBRID, or TRADITIONAL)
# ============================================================


# ============================================================
# DRONE OPERATIONAL CONSTRAINTS
# Based on DGCA regulations and DroneX fleet specifications
# ============================================================

# Maximum package weight drone can carry (kg)
DRONE_MAX_WEIGHT_KG = 25.0

# Maximum drone-only range (km) - urban limit per DGCA
DRONE_MAX_RANGE_KM_URBAN = 50

# Maximum drone-only range (km) - rural/semi-urban
DRONE_MAX_RANGE_KM_RURAL = 100

# Maximum distance for hybrid model (air/road + drone last-mile)
HYBRID_LAST_MILE_KM = 30

# Drone fleet charging hubs (major logistics cities)
DRONE_HUB_CITIES = [
    "Delhi", "Mumbai", "Bangalore", "Hyderabad", "Chennai",
    "Pune", "Kolkata", "Ahmedabad", "Jaipur"
]

# Keywords in notes that disqualify drone delivery
DRONE_DISQUALIFYING_KEYWORDS = [
    "temperature-sensitive",  # Refrigerated cargo can't use drones
    "hazardous",
    "bulk"
]


# ============================================================
# FUNCTION: Evaluate drone feasibility
# ============================================================

def evaluate_drone_feasibility(shipment_data: dict, weather_context: str) -> dict:
    """
    Runs a multi-factor drone feasibility check.

    shipment_data: dict from ShipmentDataAgent (weight, distance, etc.)
    weather_context: string from WeatherTrafficAgent (RAG context)
    Returns: dict with feasibility result and explanation
    """

    # Handle case where no shipment data exists
    if not shipment_data:
        return {
            "drone_model": "UNKNOWN",
            "drone_feasible": False,
            "drone_score": 0,
            "drone_explanation": "No shipment data available to assess drone feasibility.",
            "recommendation": "Unable to assess without shipment data."
        }

    # ---- Extract shipment fields ----
    weight = float(shipment_data.get("weight_kg", 9999))
    distance = int(shipment_data.get("distance_km", 9999))
    origin = shipment_data.get("origin", "")
    destination = shipment_data.get("destination", "")
    notes = (shipment_data.get("notes") or "").lower()
    weather_flag = int(shipment_data.get("weather_flag", 0))

    # ---- Initialize scoring (0-100) ----
    # Higher score = more drone-friendly
    score = 100
    disqualifiers = []
    advantages = []

    # ---- CHECK 1: Weight constraint ----
    if weight > DRONE_MAX_WEIGHT_KG:
        score -= 60  # Hard disqualifier for pure drone
        disqualifiers.append(f"Weight {weight} kg exceeds drone limit of {DRONE_MAX_WEIGHT_KG} kg")
    else:
        advantages.append(f"Weight {weight} kg is within drone payload limit ✅")

    # ---- CHECK 2: Distance constraint ----
    if distance <= DRONE_MAX_RANGE_KM_URBAN:
        # Fully within drone range — pure drone delivery possible
        advantages.append(f"Distance {distance} km is within urban drone range ({DRONE_MAX_RANGE_KM_URBAN} km) ✅")
    elif distance <= DRONE_MAX_RANGE_KM_RURAL:
        # Rural range — possible with rural approval
        score -= 10
        advantages.append(f"Distance {distance} km within rural drone range ({DRONE_MAX_RANGE_KM_RURAL} km) ✅")
    elif distance > DRONE_MAX_RANGE_KM_RURAL:
        # Too far for pure drone, but hybrid is possible
        score -= 40
        disqualifiers.append(f"Distance {distance} km exceeds drone range. Hybrid delivery needed.")

    # ---- CHECK 3: Weather conditions ----
    # Check for adverse weather keywords in RAG context
    adverse_keywords = ["wind speed > 40", "heavy rain", "fog", "cyclone", "grounded", "suspended", "prohibited"]
    weather_adverse = any(kw in weather_context.lower() for kw in adverse_keywords)

    if weather_flag or weather_adverse:
        score -= 25
        disqualifiers.append("Adverse weather conditions detected — drone flight risk elevated ⚠️")
    else:
        advantages.append("Weather conditions acceptable for drone operations ✅")

    # ---- CHECK 4: Hub availability at destination ----
    if destination in DRONE_HUB_CITIES:
        advantages.append(f"{destination} has a DroneX charging hub ✅")
    else:
        score -= 10
        disqualifiers.append(f"No DroneX hub at {destination} — drone last-mile range limited")

    # ---- CHECK 5: Cargo type restrictions ----
    for kw in DRONE_DISQUALIFYING_KEYWORDS:
        if kw in notes:
            score -= 30
            disqualifiers.append(f"Cargo note '{kw}' disqualifies drone delivery")

    # ---- DETERMINE DELIVERY MODEL ----
    score = max(0, score)  # Clamp to minimum 0

    if score >= 70 and weight <= DRONE_MAX_WEIGHT_KG and distance <= DRONE_MAX_RANGE_KM_RURAL:
        drone_model = "PURE_DRONE"
        drone_feasible = True
        recommendation = f"✈️ Pure drone delivery recommended. Deploy DroneX from {origin} to {destination}."

    elif score >= 40 or (weight <= DRONE_MAX_WEIGHT_KG and distance > DRONE_MAX_RANGE_KM_RURAL):
        # Hybrid: road/air to nearest hub + drone last-mile
        drone_model = "HYBRID"
        drone_feasible = True
        nearest_hub = destination if destination in DRONE_HUB_CITIES else "nearest DroneX hub"
        recommendation = (
            f"🚁 Hybrid delivery recommended. Use road/air freight to {nearest_hub}, "
            f"then drone last-mile delivery to final destination."
        )
    else:
        drone_model = "TRADITIONAL"
        drone_feasible = False
        recommendation = f"🚛 Traditional delivery recommended (road/air/rail). Drone not viable for this shipment."

    # ---- BUILD EXPLANATION ----
    explanation_parts = []
    if advantages:
        explanation_parts.append("Drone Advantages:\n" + "\n".join(f"  + {a}" for a in advantages))
    if disqualifiers:
        explanation_parts.append("Drone Constraints:\n" + "\n".join(f"  - {d}" for d in disqualifiers))

    drone_explanation = "\n".join(explanation_parts)

    return {
        "drone_model": drone_model,
        "drone_feasible": drone_feasible,
        "drone_score": score,
        "drone_explanation": drone_explanation,
        "recommendation": recommendation
    }


# ============================================================
# AGENT MAIN FUNCTION: Called by Orchestrator
# ============================================================

def run_drone_feasibility_agent(state: dict) -> dict:
    """
    Main entry point for this agent in the LangGraph pipeline.
    Evaluates drone delivery feasibility using shipment data
    and weather context already gathered by previous agents.

    state: LangGraph shared state (contains shipment_data + rag_context)
    Returns: updated state with drone feasibility result
    """
    shipment_data = state.get("shipment_data", {})
    weather_context = state.get("rag_context", "")

    print(f"\n🚁 [DroneFeasibilityAgent] Evaluating drone viability...")

    # Run the feasibility logic
    result = evaluate_drone_feasibility(shipment_data, weather_context)

    print(f"   Drone Model: {result['drone_model']} | Score: {result['drone_score']}/100")
    print(f"   ✅ {result['recommendation']}")

    # Update the shared LangGraph state
    return {
        **state,
        "drone_model": result["drone_model"],
        "drone_feasible": result["drone_feasible"],
        "drone_score": result["drone_score"],
        "drone_explanation": result["drone_explanation"],
        "drone_recommendation": result["recommendation"]
    }
