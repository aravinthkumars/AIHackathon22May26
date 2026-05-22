# ============================================================
# shipment_data_agent.py
# PURPOSE: Queries the SQLite database to retrieve structured
#          shipment records. This is the "memory" agent that
#          knows everything about a specific shipment.
#
# WHY SQLite: Structured data (IDs, dates, weights, routes) lives
#             in a relational DB. We use SQL queries for precise
#             lookups — faster and more reliable than vector search
#             for exact data retrieval.
#
# ROLE IN PIPELINE: Called by Orchestrator when a user mentions
#                   a specific shipment ID or route query.
# ============================================================

import sqlite3   # Built-in Python SQLite library
import os        # For file path construction
import re        # For extracting shipment ID from user text

# ============================================================
# CONFIGURATION
# ============================================================

# Path to the SQLite database file
DB_PATH = os.path.join(os.path.dirname(__file__), "..", "db", "shipments.db")


# ============================================================
# FUNCTION: Extract shipment ID from user query text
# ============================================================

def extract_shipment_id(query: str) -> str | None:
    """
    Uses regex to find a shipment ID pattern in the user's query.
    Pattern: SHP- followed by 4 digits (e.g., SHP-1042)

    query: raw user input string
    Returns: matched shipment ID string, or None if not found
    """
    # Regex pattern: SHP- followed by 3-6 digits (case-insensitive)
    match = re.search(r"SHP-\d{3,6}", query, re.IGNORECASE)

    if match:
        # Return uppercased match e.g. "shp-1042" → "SHP-1042"
        return match.group(0).upper()

    return None


# ============================================================
# FUNCTION: Fetch shipment by ID
# ============================================================

def get_shipment_by_id(shipment_id: str) -> dict | None:
    """
    Queries the database for a specific shipment record.

    shipment_id: e.g. "SHP-1042"
    Returns: dict with all shipment fields, or None if not found
    """
    try:
        # Connect to the SQLite database file
        conn = sqlite3.connect(DB_PATH)

        # row_factory enables dict-style access: row["origin"] instead of row[0]
        conn.row_factory = sqlite3.Row

        cursor = conn.cursor()

        # Parameterized query prevents SQL injection attacks
        cursor.execute(
            "SELECT * FROM shipments WHERE id = ?",
            (shipment_id,)
        )

        row = cursor.fetchone()
        conn.close()

        if row:
            # Convert sqlite3.Row to a plain Python dictionary
            return dict(row)

        return None  # Shipment not found

    except sqlite3.Error as e:
        print(f"❌ Database error in get_shipment_by_id: {str(e)}")
        return None


# ============================================================
# FUNCTION: Fetch all shipments with optional filters
# ============================================================

def get_shipments(
    status: str = None,
    risk_level: str = None,
    origin: str = None,
    destination: str = None,
    limit: int = 20
) -> list[dict]:
    """
    Retrieves multiple shipment records with optional filters.
    Used for dashboard overview and risk analysis queries.

    Returns: list of shipment dicts
    """
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        # Build SQL query dynamically based on provided filters
        query = "SELECT * FROM shipments WHERE 1=1"
        params = []

        # Append filter conditions only if the parameter was provided
        if status:
            query += " AND status = ?"
            params.append(status.upper())

        if risk_level:
            query += " AND risk_level = ?"
            params.append(risk_level.upper())

        if origin:
            query += " AND origin LIKE ?"
            params.append(f"%{origin}%")

        if destination:
            query += " AND destination LIKE ?"
            params.append(f"%{destination}%")

        # Limit results to avoid overwhelming the LLM context window
        query += f" LIMIT {limit}"

        cursor.execute(query, params)
        rows = cursor.fetchall()
        conn.close()

        # Convert each sqlite3.Row to a dict
        return [dict(row) for row in rows]

    except sqlite3.Error as e:
        print(f"❌ Database error in get_shipments: {str(e)}")
        return []


# ============================================================
# FUNCTION: Get high-risk shipments (for dashboard alerts)
# ============================================================

def get_high_risk_shipments(limit: int = 10) -> list[dict]:
    """
    Returns shipments with HIGH or CRITICAL risk level.
    Used to populate the dashboard alert panel.
    """
    return get_shipments(risk_level=None, limit=limit)


def get_all_shipments_for_dashboard(limit: int = 50) -> list[dict]:
    """
    Returns all shipments for the main dashboard table.
    """
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute(
            "SELECT * FROM shipments ORDER BY risk_level DESC LIMIT ?",
            (limit,)
        )
        rows = cursor.fetchall()
        conn.close()
        return [dict(row) for row in rows]
    except sqlite3.Error as e:
        print(f"❌ Database error: {str(e)}")
        return []


# ============================================================
# AGENT MAIN FUNCTION: Called by Orchestrator
# ============================================================

def run_shipment_data_agent(state: dict) -> dict:
    """
    Main entry point called by LangGraph orchestrator.
    Reads the user query from state, extracts shipment ID,
    fetches the record, and appends context to state.

    state: LangGraph shared state dict (passed between agents)
    Returns: updated state dict with shipment data added
    """
    # Get user query from shared state
    query = state.get("query", "")

    print(f"\n🚢 [ShipmentDataAgent] Processing query: '{query[:80]}...'")

    # Try to extract a specific shipment ID from the query
    shipment_id = extract_shipment_id(query)

    if shipment_id:
        # Specific shipment lookup
        print(f"   Found shipment ID: {shipment_id}")
        shipment = get_shipment_by_id(shipment_id)

        if shipment:
            # Format shipment data as readable text for LLM context
            shipment_context = f"""
SHIPMENT DETAILS:
- ID: {shipment['id']}
- Route: {shipment['origin']} → {shipment['destination']}
- Carrier: {shipment['carrier']}
- Delivery Mode: {shipment['mode']}
- Package Weight: {shipment['weight_kg']} kg
- Distance: {shipment['distance_km']} km
- Current Status: {shipment['status']}
- Scheduled Delivery: {shipment['scheduled_date']}
- Current Risk Level: {shipment['risk_level']}
- Weather Alert: {'YES' if shipment['weather_flag'] else 'NO'}
- Traffic Alert: {'YES' if shipment['traffic_flag'] else 'NO'}
- Drone Eligible: {'YES' if shipment['drone_eligible'] else 'NO'}
- Notes: {shipment['notes'] or 'None'}
"""
        else:
            shipment_context = f"No shipment found with ID: {shipment_id}"
            shipment = {}

    else:
        # General query — fetch overview of recent/risky shipments
        print("   No specific shipment ID found. Fetching overview.")
        shipments = get_shipments(limit=5)
        if shipments:
            lines = [f"- {s['id']}: {s['origin']}→{s['destination']} | {s['mode']} | Risk: {s['risk_level']} | Status: {s['status']}" for s in shipments]
            shipment_context = "RECENT SHIPMENTS OVERVIEW:\n" + "\n".join(lines)
            shipment = {}
        else:
            shipment_context = "No shipment data available."
            shipment = {}

    print(f"   ✅ Shipment context ready ({len(shipment_context)} chars)")

    # Update the shared LangGraph state with retrieved data
    return {
        **state,
        "shipment_context": shipment_context,
        "shipment_data": shipment
    }
