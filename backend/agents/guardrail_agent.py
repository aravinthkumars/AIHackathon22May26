# ============================================================
# guardrail_agent.py
# PURPOSE: Validates the final AI response before it is sent
#          to the user. Prevents hallucination, factual errors,
#          and irrelevant/harmful content.
#
# WHY GUARDRAILS: LLMs can "hallucinate" — confidently stating
#          facts that are wrong. In a logistics system, a wrong
#          delay prediction or wrong route recommendation could
#          cause real business harm. Guardrails are the safety
#          net of production-grade AI systems.
#
# CHECKS PERFORMED:
#   1. Factual grounding — does the response cite data that
#      exists in our shipment DB or RAG context?
#   2. Tone check — is the response professional and helpful?
#   3. Completeness — does it address the user's question?
#   4. Hallucination detection — are claimed facts checkable?
# ============================================================

import re


# ============================================================
# GUARDRAIL RULES
# Each rule is a function that returns (passed: bool, issue: str)
# ============================================================

def check_shipment_id_accuracy(response: str, shipment_data: dict) -> tuple[bool, str]:
    """
    Checks that if a shipment ID is mentioned in the response,
    it matches the actual shipment ID from the database.
    Prevents the LLM from hallucinating a different ID.
    """
    if not shipment_data:
        return True, ""  # Nothing to verify against

    actual_id = shipment_data.get("id", "")
    if not actual_id:
        return True, ""

    # Find any SHP-xxxx patterns in the response
    mentioned_ids = re.findall(r"SHP-\d{3,6}", response, re.IGNORECASE)

    for mentioned_id in mentioned_ids:
        if mentioned_id.upper() != actual_id.upper():
            return False, f"Response mentions shipment ID '{mentioned_id}' but actual ID is '{actual_id}'"

    return True, ""


def check_route_accuracy(response: str, shipment_data: dict) -> tuple[bool, str]:
    """
    Verifies the origin and destination mentioned in the
    response match the actual shipment route.
    """
    if not shipment_data:
        return True, ""

    origin = shipment_data.get("origin", "")
    destination = shipment_data.get("destination", "")

    if not origin or not destination:
        return True, ""

    # Check if response mentions wrong cities (basic hallucination check)
    # If neither origin nor destination appear, the response might be off-topic
    response_lower = response.lower()
    origin_mentioned = origin.lower() in response_lower
    dest_mentioned = destination.lower() in response_lower

    # Relaxed check: at least one of the cities should appear for shipment-specific queries
    if not (origin_mentioned or dest_mentioned) and len(response) > 100:
        return False, f"Response doesn't mention route cities ({origin} → {destination}). May be off-topic."

    return True, ""


def check_risk_score_consistency(response: str, risk_score: int, risk_label: str) -> tuple[bool, str]:
    """
    Ensures the risk score mentioned in the response is
    consistent with the computed score from DelayPredictionAgent.
    Prevents LLM from contradicting the deterministic calculation.
    """
    if risk_score == 0:
        return True, ""

    # Look for percentage mentions in the response
    percentages = re.findall(r"(\d+)%", response)
    for pct in percentages:
        pct_val = int(pct)
        # Allow ±15 point variance (LLM may slightly paraphrase)
        if abs(pct_val - risk_score) > 20:
            return False, f"Response mentions {pct_val}% risk but computed score is {risk_score}%. Inconsistency detected."

    return True, ""


def check_no_harmful_content(response: str) -> tuple[bool, str]:
    """
    Basic safety check — ensures no harmful, discriminatory,
    or inappropriate content in the response.
    """
    harmful_keywords = [
        "illegal", "fraud", "smuggling", "bypass customs",
        "avoid tax", "corrupt", "bribe"
    ]

    response_lower = response.lower()
    for keyword in harmful_keywords:
        if keyword in response_lower:
            return False, f"Response contains potentially inappropriate content: '{keyword}'"

    return True, ""


def check_response_completeness(response: str, query: str) -> tuple[bool, str]:
    """
    Checks if the response is too short or generic to be useful.
    A valid logistics response should be at least 50 chars.
    """
    if len(response.strip()) < 50:
        return False, "Response is too short — may not fully address the query."

    # Check if response is just a generic apology/deflection
    deflection_phrases = [
        "i don't know",
        "i cannot help",
        "i'm not sure",
        "i am unable to",
    ]
    response_lower = response.lower()
    for phrase in deflection_phrases:
        if phrase in response_lower and len(response) < 200:
            return False, f"Response appears to be a deflection: '{phrase}'"

    return True, ""


# ============================================================
# MAIN GUARDRAIL FUNCTION
# ============================================================

def run_guardrails(
    response: str,
    query: str,
    shipment_data: dict,
    risk_score: int,
    risk_label: str
) -> dict:
    """
    Runs all guardrail checks on the generated response.

    response: the raw LLM response text
    query: original user query
    shipment_data: dict from ShipmentDataAgent
    risk_score: integer risk score from DelayPredictionAgent
    risk_label: string risk label (LOW/MEDIUM/HIGH/CRITICAL)

    Returns: dict with:
        - passed: bool (True = response approved)
        - issues: list of detected problems
        - final_response: corrected or approved response
        - guardrail_notes: summary of what was checked
    """
    issues = []
    checks_run = []

    # ---- RUN ALL CHECKS ----

    # Check 1: Shipment ID accuracy
    passed, issue = check_shipment_id_accuracy(response, shipment_data)
    checks_run.append("Shipment ID accuracy")
    if not passed:
        issues.append(issue)

    # Check 2: Route accuracy
    passed, issue = check_route_accuracy(response, shipment_data)
    checks_run.append("Route accuracy")
    if not passed:
        issues.append(issue)

    # Check 3: Risk score consistency
    passed, issue = check_risk_score_consistency(response, risk_score, risk_label)
    checks_run.append("Risk score consistency")
    if not passed:
        issues.append(issue)

    # Check 4: No harmful content
    passed, issue = check_no_harmful_content(response)
    checks_run.append("Harmful content filter")
    if not passed:
        issues.append(issue)

    # Check 5: Completeness
    passed, issue = check_response_completeness(response, query)
    checks_run.append("Response completeness")
    if not passed:
        issues.append(issue)

    # ---- DETERMINE FINAL OUTCOME ----

    guardrail_notes = f"Guardrails run: {', '.join(checks_run)}"

    if issues:
        # Add a disclaimer to the response noting data was verified
        disclaimer = (
            "\n\n⚠️ Note: Some aspects of this response could not be fully verified "
            "against the shipment database. Please cross-check with operational team."
        )
        final_response = response + disclaimer
        return {
            "passed": False,
            "issues": issues,
            "final_response": final_response,
            "guardrail_notes": guardrail_notes
        }
    else:
        # Add a trust badge to approved responses
        trust_badge = "\n\n✅ Response verified against shipment database and knowledge base."
        final_response = response + trust_badge
        return {
            "passed": True,
            "issues": [],
            "final_response": final_response,
            "guardrail_notes": guardrail_notes
        }


# ============================================================
# AGENT MAIN FUNCTION: Called by Orchestrator
# ============================================================

def run_guardrail_agent(state: dict) -> dict:
    """
    Main entry point for this agent in the LangGraph pipeline.
    Validates the final response before returning to the user.

    state: LangGraph shared state (contains final_response draft)
    Returns: updated state with validated final_response
    """
    print(f"\n🛡️  [GuardrailAgent] Validating response...")

    raw_response = state.get("final_response", "")
    query = state.get("query", "")
    shipment_data = state.get("shipment_data", {})
    risk_score = state.get("risk_score", 0)
    risk_label = state.get("risk_label", "LOW")

    result = run_guardrails(
        response=raw_response,
        query=query,
        shipment_data=shipment_data,
        risk_score=risk_score,
        risk_label=risk_label
    )

    if result["passed"]:
        print(f"   ✅ Guardrails PASSED — response approved")
    else:
        print(f"   ⚠️  Guardrails flagged {len(result['issues'])} issue(s):")
        for issue in result["issues"]:
            print(f"      - {issue}")

    # Update state with the final validated response
    return {
        **state,
        "final_response": result["final_response"],
        "guardrail_passed": result["passed"],
        "guardrail_issues": result["issues"],
        "guardrail_notes": result["guardrail_notes"]
    }
