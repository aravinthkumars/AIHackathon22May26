# ============================================================
# synthetic_data_generator.py
# PURPOSE: Creates a SQLite database with realistic synthetic
#          shipment data. This simulates what a real logistics
#          company would have in their operational database.
# WHY SQLite: Lightweight, file-based, no server needed.
#             Perfect for hackathon prototype. In production,
#             this would be PostgreSQL or a cloud DB.
# ============================================================

import sqlite3   # Built-in Python library for SQLite
import random    # For generating random values
import os        # For file path operations
from datetime import datetime, timedelta  # For date calculations

# ============================================================
# CONFIGURATION
# ============================================================

# Path to the SQLite database file (relative to this script)
DB_PATH = os.path.join(os.path.dirname(__file__), "..", "db", "shipments.db")

# Indian cities used as origin/destination hubs
CITIES = [
    "Mumbai", "Delhi", "Bangalore", "Chennai", "Hyderabad",
    "Kolkata", "Pune", "Ahmedabad", "Jaipur", "Lucknow",
    "Bhopal", "Nagpur", "Surat", "Indore", "Chandigarh"
]

# Delivery modes available
# DRONE = small packages, short distance
# ROAD  = bulk, cross-city
# AIR   = urgent, long distance
# RAIL  = heavy cargo
DELIVERY_MODES = ["DRONE", "ROAD", "AIR", "RAIL"]

# Carriers (logistics companies)
CARRIERS = ["BlueDart", "DHL", "FedEx", "DTDC", "Delhivery", "Ekart", "DroneX"]

# Shipment status options
STATUSES = ["IN_TRANSIT", "DELAYED", "DELIVERED", "AT_HUB", "OUT_FOR_DELIVERY"]

# Risk levels (will be updated by AI agents dynamically)
RISK_LEVELS = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]


# ============================================================
# CURATED DRONE COMPLIANCE TEST SHIPMENTS
# These records are intentionally designed for jury demos.
# They cover different DGCA compliance outcomes:
#   - COMPLIANT drone shipment
#   - NON_COMPLIANT due to payload > 25 kg
#   - NON_COMPLIANT due to BVLOS route > 100 km
#   - NON_COMPLIANT due to hazardous cargo
#   - Weather-sensitive drone shipment
# ============================================================

COMPLIANCE_TEST_SHIPMENTS = [
    (
        "SHP-9001", "Bangalore", "Chennai", "DroneX", "DRONE",
        8.5, 80, "IN_TRANSIT", "", None, 0, "LOW",
        0, 1, 1, "DGCA demo: compliant drone payload within 25kg and route within 100km"
    ),
    (
        "SHP-9002", "Mumbai", "Pune", "DroneX", "DRONE",
        32.0, 90, "AT_HUB", "", None, 0, "HIGH",
        1, 1, 0, "DGCA demo: non-compliant payload exceeds 25kg commercial drone limit"
    ),
    (
        "SHP-9003", "Delhi", "Jaipur", "DroneX", "DRONE",
        12.0, 280, "IN_TRANSIT", "", None, 0, "HIGH",
        0, 1, 0, "DGCA demo: non-compliant BVLOS route exceeds 100km approval limit"
    ),
    (
        "SHP-9004", "Hyderabad", "Bangalore", "DroneX", "DRONE",
        5.0, 70, "AT_HUB", "", None, 0, "CRITICAL",
        0, 0, 0, "DGCA demo: hazardous flammable chemical cargo prohibited for drone transport"
    ),
    (
        "SHP-9005", "Kolkata", "Hyderabad", "DroneX", "DRONE",
        6.0, 75, "IN_TRANSIT", "", None, 0, "CRITICAL",
        1, 0, 1, "DGCA demo: weather-sensitive drone shipment during cyclone watch"
    ),
    (
        "SHP-9006", "Ahmedabad", "Jaipur", "DroneX", "DRONE",
        10.0, 65, "IN_TRANSIT", "", None, 0, "HIGH",
        1, 0, 1, "DGCA demo: extreme heat may degrade drone battery and require review"
    ),
]


# ============================================================
# FUNCTION: Create database tables
# ============================================================

def create_tables(conn):
    """
    Creates the shipments table in SQLite.
    Each row = one shipment record with all relevant metadata.
    """
    cursor = conn.cursor()

    # Drop table if it already exists (fresh start each run)
    cursor.execute("DROP TABLE IF EXISTS shipments")

    # Create shipments table with all required columns
    cursor.execute("""
        CREATE TABLE shipments (
            id              TEXT PRIMARY KEY,    -- Unique shipment ID e.g. SHP-1001
            origin          TEXT NOT NULL,       -- Source city
            destination     TEXT NOT NULL,       -- Destination city
            carrier         TEXT NOT NULL,       -- Logistics company
            mode            TEXT NOT NULL,       -- DRONE / ROAD / AIR / RAIL
            weight_kg       REAL NOT NULL,       -- Package weight in kilograms
            distance_km     INTEGER NOT NULL,    -- Route distance in kilometers
            status          TEXT NOT NULL,       -- Current shipment status
            scheduled_date  TEXT NOT NULL,       -- Expected delivery date (ISO format)
            actual_date     TEXT,                -- Actual delivery date (NULL if not delivered)
            delay_hours     INTEGER DEFAULT 0,   -- Hours delayed (0 if on time)
            risk_level      TEXT DEFAULT 'LOW',  -- AI-computed risk level
            weather_flag    INTEGER DEFAULT 0,   -- 1 if adverse weather detected
            traffic_flag    INTEGER DEFAULT 0,   -- 1 if traffic congestion detected
            drone_eligible  INTEGER DEFAULT 0,   -- 1 if package qualifies for drone delivery
            notes           TEXT                 -- Any extra notes about the shipment
        )
    """)

    # Commit the table creation
    conn.commit()
    print("✅ Table 'shipments' created successfully.")


# ============================================================
# FUNCTION: Generate a single synthetic shipment record
# ============================================================

def generate_shipment(index):
    """
    Generates one realistic shipment record.
    index: integer used to create unique shipment ID
    """

    # Unique shipment ID like SHP-1001, SHP-1002, etc.
    shipment_id = f"SHP-{1000 + index}"

    # Pick random origin and destination (must be different cities)
    origin = random.choice(CITIES)
    destination = random.choice([c for c in CITIES if c != origin])

    # Random carrier and delivery mode
    carrier = random.choice(CARRIERS)
    mode = random.choice(DELIVERY_MODES)

    # Weight: drones handle up to 25kg, others can handle more
    if mode == "DRONE":
        weight_kg = round(random.uniform(0.5, 25.0), 2)
    else:
        weight_kg = round(random.uniform(5.0, 500.0), 2)

    # Approximate distance between cities (simplified random range)
    distance_km = random.randint(50, 2500)

    # Status: randomly assigned with weighted probability
    # More shipments should be IN_TRANSIT (realistic)
    status = random.choices(
        STATUSES,
        weights=[40, 20, 25, 10, 5],  # probability weights
        k=1
    )[0]

    # Scheduled delivery: within next 7 days from today
    scheduled_date = (datetime.now() + timedelta(days=random.randint(1, 7))).strftime("%Y-%m-%d")

    # Actual delivery: only set if status is DELIVERED
    actual_date = None
    delay_hours = 0
    if status == "DELIVERED":
        delay_hours = random.randint(0, 48)  # 0-48 hours of possible delay
        actual_date = (datetime.now() - timedelta(hours=delay_hours)).strftime("%Y-%m-%d")

    # Risk level: higher risk if delayed or CRITICAL
    if status == "DELAYED":
        risk_level = random.choice(["HIGH", "CRITICAL"])
    elif status == "IN_TRANSIT":
        risk_level = random.choice(["LOW", "MEDIUM", "HIGH"])
    else:
        risk_level = "LOW"

    # Weather and traffic flags (randomly simulate adverse conditions)
    weather_flag = 1 if random.random() < 0.35 else 0   # 35% chance of bad weather
    traffic_flag = 1 if random.random() < 0.40 else 0   # 40% chance of traffic

    # Drone eligibility: weight <= 25kg AND distance <= 100km
    drone_eligible = 1 if (weight_kg <= 25.0 and distance_km <= 100) else 0

    # Notes: auto-generated contextual note
    notes_options = [
        "Fragile - handle with care",
        "Priority delivery requested",
        "Customs clearance pending",
        "Temperature-sensitive cargo",
        "Customer requested contactless delivery",
        "Last-mile drone delivery preferred",
        "",  # some shipments have no notes
    ]
    notes = random.choice(notes_options)

    # Return as a tuple matching the column order in the table
    return (
        shipment_id, origin, destination, carrier, mode,
        weight_kg, distance_km, status, scheduled_date,
        actual_date, delay_hours, risk_level,
        weather_flag, traffic_flag, drone_eligible, notes
    )


# ============================================================
# FUNCTION: Insert all generated shipments into the database
# ============================================================

def populate_database(conn, count=60):
    """
    Generates 'count' synthetic shipments and inserts into DB.
    60 records gives a realistic dataset for demo purposes.
    """
    cursor = conn.cursor()

    # SQL insert statement matching all 16 columns
    insert_sql = """
        INSERT INTO shipments VALUES (
            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
        )
    """

    shipments = []
    for i in range(count):
        shipment = generate_shipment(i + 1)
        shipments.append(shipment)

    today = datetime.now()
    curated_shipments = []
    for offset, shipment in enumerate(COMPLIANCE_TEST_SHIPMENTS, start=1):
        shipment_list = list(shipment)
        shipment_list[8] = (today + timedelta(days=offset)).strftime("%Y-%m-%d")
        curated_shipments.append(tuple(shipment_list))

    shipments.extend(curated_shipments)

    # executemany inserts all records in one efficient batch operation
    cursor.executemany(insert_sql, shipments)
    conn.commit()

    print(f"✅ {count} random synthetic shipments inserted into database.")
    print(f"✅ {len(curated_shipments)} curated drone compliance demo shipments inserted.")


# ============================================================
# FUNCTION: Verify data by printing a sample
# ============================================================

def verify_data(conn):
    """
    Runs a quick sanity check by printing first 5 records.
    """
    cursor = conn.cursor()
    cursor.execute("SELECT id, origin, destination, mode, risk_level, status FROM shipments LIMIT 5")
    rows = cursor.fetchall()

    print("\n📦 Sample Shipment Records:")
    print("-" * 70)
    for row in rows:
        print(f"  {row[0]} | {row[1]} → {row[2]} | Mode: {row[3]} | Risk: {row[4]} | Status: {row[5]}")
    print("-" * 70)

    # Count by risk level
    cursor.execute("SELECT risk_level, COUNT(*) FROM shipments GROUP BY risk_level")
    risk_counts = cursor.fetchall()
    print("\n📊 Risk Distribution:")
    for level, count in risk_counts:
        print(f"  {level}: {count} shipments")

    cursor.execute("""
        SELECT id, origin, destination, weight_kg, distance_km, risk_level, drone_eligible, notes
        FROM shipments
        WHERE id LIKE 'SHP-900%'
        ORDER BY id
    """)
    demo_rows = cursor.fetchall()
    print("\n🚁 Drone Compliance Demo Shipments:")
    print("-" * 90)
    for row in demo_rows:
        eligible = "YES" if row[6] else "NO"
        print(f"  {row[0]} | {row[1]} → {row[2]} | {row[3]}kg | {row[4]}km | Drone Eligible: {eligible} | Risk: {row[5]}")
        print(f"       {row[7]}")


# ============================================================
# MAIN EXECUTION
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  SYNTHETIC DATA GENERATOR - Travel Logistics AI")
    print("=" * 60)

    # Ensure the db directory exists before creating the file
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

    # Connect to SQLite (creates the file if it doesn't exist)
    conn = sqlite3.connect(DB_PATH)
    print(f"✅ Connected to database: {DB_PATH}")

    # Step 1: Create table structure
    create_tables(conn)

    # Step 2: Insert synthetic shipment data
    populate_database(conn, count=60)

    # Step 3: Verify the data looks correct
    verify_data(conn)

    # Close the database connection
    conn.close()
    print("\n✅ Database generation complete!")
