# ============================================================
# faiss_compliance_loader.py
# PURPOSE: Builds a FAISS vector index from DGCA drone
#          regulatory compliance documents. This index is
#          used by the DroneComplianceAgent to RAG-verify
#          whether a drone operation is legally permitted.
#
# WHY FAISS (not ChromaDB):
#   FAISS (Facebook AI Similarity Search) is an ultra-fast,
#   in-memory vector similarity library. It's ideal for
#   compliance checks because:
#   - Extremely low latency (sub-millisecond search)
#   - No server required — runs as a library
#   - Deterministic — same query always returns same result
#   - Industry standard for production RAG pipelines
#   ChromaDB is used for operational knowledge (weather/traffic)
#   FAISS is used for compliance (static regulatory rules).
#   Separating them follows the Single Responsibility Principle.
#
# OUTPUT: Two files saved to backend/db/faiss_compliance/
#   - compliance.index  → FAISS binary index
#   - compliance_docs.json → source texts + metadata (doc store)
# ============================================================

import os
import json
import numpy as np
import requests
import urllib3
import faiss

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

from dotenv import load_dotenv

# Load .env from parent directory
env_path = os.path.join(os.path.dirname(__file__), "..", ".env")
load_dotenv(env_path)

# ============================================================
# CONFIGURATION
# ============================================================

API_KEY = os.getenv("GENAI_API_KEY")
BASE_URL = os.getenv("GENAI_BASE_URL")
EMBEDDING_MODEL = os.getenv("GENAI_EMBEDDING_MODEL")

# Directory where FAISS index and doc store will be saved
FAISS_DIR = os.path.join(os.path.dirname(__file__), "..", "db", "faiss_compliance")
FAISS_INDEX_PATH = os.path.join(FAISS_DIR, "compliance.index")
FAISS_DOCS_PATH  = os.path.join(FAISS_DIR, "compliance_docs.json")


# ============================================================
# DGCA DRONE COMPLIANCE DOCUMENTS
# These represent the regulatory rules that must be verified
# before any drone delivery operation is initiated in India.
# In production, these would be loaded from official DGCA
# portal PDFs or the Digital Sky platform API.
# ============================================================

COMPLIANCE_DOCUMENTS = [

    # ---- WEIGHT & PAYLOAD RULES ----
    {
        "id": "dgca_weight_001",
        "text": "Under DGCA UAS Rules 2021, drones are classified by weight: Nano (under 250g), Micro (250g-2kg), Small (2kg-25kg), Medium (25kg-150kg), Large (above 150kg). Commercial delivery drones carrying cargo must be registered under the Small or Medium category. Maximum payload for commercial drone delivery is 25 kg under current DGCA approval for Remotely Piloted Aircraft Systems (RPAS). Any shipment exceeding 25 kg is NOT eligible for drone delivery without special DGCA heavy-lift approval.",
        "metadata": {"category": "weight_limit", "authority": "DGCA", "rule": "UAS_Rules_2021", "max_payload_kg": 25}
    },
    {
        "id": "dgca_weight_002",
        "text": "Drones carrying hazardous materials, flammable liquids, explosives, or radioactive materials are strictly prohibited under DGCA regulations regardless of weight. Shipments containing lithium batteries exceeding 100Wh must obtain special DGCA dangerous goods approval before drone transport.",
        "metadata": {"category": "weight_limit", "authority": "DGCA", "rule": "Dangerous_Goods"}
    },

    # ---- ALTITUDE & AIRSPACE RULES ----
    {
        "id": "dgca_airspace_001",
        "text": "Drone operations in India are restricted to three airspace zones: Green Zone (operations up to 400 feet AGL permitted without ATC clearance), Yellow Zone (200-400 feet, requires ATC permission via Digital Sky platform), Red Zone (prohibited airspace). All commercial drone deliveries must operate within Green Zone unless ATC clearance is obtained. Operations within 8 km of any airport boundary are restricted Red Zone.",
        "metadata": {"category": "airspace", "authority": "DGCA", "rule": "Airspace_Classification"}
    },
    {
        "id": "dgca_airspace_002",
        "text": "No drone operations are permitted within 5 km radius of international airports, 3 km of domestic airports, 25 km of international borders, and 3 km of military installations. Drone flights over national highways, state highways, and major expressways above 400 feet require DGCA special approval. Urban operations above 200 feet require BVLOS (Beyond Visual Line of Sight) approval.",
        "metadata": {"category": "airspace", "authority": "DGCA", "rule": "No_Fly_Zones"}
    },

    # ---- WEATHER & ENVIRONMENTAL RULES ----
    {
        "id": "dgca_weather_001",
        "text": "DGCA mandates all drone operations must be suspended when: wind speed exceeds 40 km/h at operational altitude, visibility drops below 500 meters due to fog, rain, or smog, rainfall intensity exceeds 5 mm per hour, temperature falls below 0°C or exceeds 45°C at take-off location, or during thunderstorm or lightning warnings issued by IMD. Operations must cease immediately if in-flight wind gust exceeds 50 km/h.",
        "metadata": {"category": "weather_limits", "authority": "DGCA", "rule": "Meteorological_Requirements"}
    },
    {
        "id": "dgca_weather_002",
        "text": "Drone operations are strictly prohibited during cyclone warnings (any category), when IMD issues Orange or Red weather alerts for the operational region, during hailstorm conditions, or when sandstorm/dust storm visibility falls below 1 km. Night operations between sunset and sunrise require BVLOS approval and anti-collision lights. Monsoon season operations require enhanced pilot certification.",
        "metadata": {"category": "weather_limits", "authority": "DGCA", "rule": "Adverse_Weather_Protocol"}
    },

    # ---- PILOT & OPERATOR CERTIFICATION ----
    {
        "id": "dgca_certification_001",
        "text": "All commercial drone pilots must hold a valid Remote Pilot Certificate (RPC) issued by DGCA. The RPC requires: minimum age of 18 years, Class 2 medical fitness certificate, theoretical knowledge exam with minimum 75% score, practical flight test with at least 25 hours logged flight time. RPC must be renewed every 5 years. Operations without valid RPC attract penalties up to Rs. 1 lakh and imprisonment up to 1 year.",
        "metadata": {"category": "pilot_certification", "authority": "DGCA", "rule": "Remote_Pilot_Certificate"}
    },
    {
        "id": "dgca_certification_002",
        "text": "Drone operators must obtain Unique Identification Number (UIN) for each drone from DGCA Digital Sky platform. Commercial operations require Unmanned Aircraft Operator Permit (UAOP). UAOP application requires: proof of UIN for each drone, insurance certificate (minimum Rs. 10 lakh third-party liability), security clearance from Ministry of Home Affairs, and operator training certificate. UAOP must be renewed annually.",
        "metadata": {"category": "operator_permit", "authority": "DGCA", "rule": "UAOP_Requirements"}
    },

    # ---- FLIGHT PLAN & OPERATIONS RULES ----
    {
        "id": "dgca_flightplan_001",
        "text": "All commercial drone delivery operations must file a flight plan on the Digital Sky Platform (digitalsky.dgca.gov.in) minimum 24 hours before flight. The flight plan must include: take-off and landing coordinates, planned route waypoints, estimated flight duration, payload description and weight, pilot RPC number, and drone UIN. Emergency flight plans for critical medical/disaster relief may be approved within 2 hours.",
        "metadata": {"category": "flight_plan", "authority": "DGCA", "rule": "Digital_Sky_FlightPlan"}
    },
    {
        "id": "dgca_flightplan_002",
        "text": "BVLOS (Beyond Visual Line of Sight) operations require separate BVLOS approval from DGCA in addition to standard UAOP. BVLOS approval requires: real-time tracking system with ATC integration, detect-and-avoid technology, encrypted communication link with range greater than operational distance, and third-party safety audit. Maximum approved BVLOS range is 100 km per approval. All urban BVLOS operations require MHA security clearance.",
        "metadata": {"category": "bvlos", "authority": "DGCA", "rule": "BVLOS_Approval"}
    },

    # ---- URBAN & POPULATED AREA RULES ----
    {
        "id": "dgca_urban_001",
        "text": "Drone deliveries in densely populated urban areas (population density > 400 persons/sq km) require: local Municipal Corporation NOC, enhanced hull insurance (minimum Rs. 50 lakh), real-time geo-fencing capability, automatic return-to-home function on signal loss, and parachute recovery system for drones above 10 kg. Flying over crowds, public gatherings, stadiums, or protest sites is strictly prohibited at all times.",
        "metadata": {"category": "urban_ops", "authority": "DGCA", "rule": "Urban_Operations"}
    },
    {
        "id": "dgca_urban_002",
        "text": "Drone landing zones in urban areas must be: minimum 10 metres from any building or structure, clearly marked with drone landing indicator, free from overhead cables and obstructions, with minimum 20 metres unobstructed approach path. No landing on rooftops without structural engineer certification. Delivery to residential balconies requires explicit resident consent filed with the operator.",
        "metadata": {"category": "urban_ops", "authority": "DGCA", "rule": "Landing_Zone_Requirements"}
    },

    # ---- PRIVACY & DATA RULES ----
    {
        "id": "dgca_privacy_001",
        "text": "Drones equipped with cameras must comply with Personal Data Protection Bill guidelines. Collection of images/video of private property without consent is prohibited. Delivery drones must disable all non-essential cameras during flight except for navigation sensors. All flight data including GPS tracks, payload data, and delivery confirmations must be stored securely for minimum 90 days and made available to DGCA on request.",
        "metadata": {"category": "privacy", "authority": "DGCA", "rule": "Data_Privacy"}
    },

    # ---- STATE-SPECIFIC RULES ----
    {
        "id": "state_rules_001",
        "text": "Several Indian states have additional drone regulations: Maharashtra requires Mumbai Metropolitan Region Development Authority (MMRDA) NOC for operations in MMR zone. Delhi requires Delhi Police Special Branch clearance for any drone operation within NDMC limits. Tamil Nadu requires state government approval for drone operations within 10 km of coastal areas. Karnataka has banned drone operations within 5 km of IT parks without STPI approval.",
        "metadata": {"category": "state_rules", "authority": "State_Govts", "rule": "State_Specific_Regs"}
    },
    {
        "id": "state_rules_002",
        "text": "During Indian Premier League (IPL), national elections, Republic Day, Independence Day, and major state festivals, DGCA issues temporary flight restrictions (TFRs). All drone operations within affected airspace are suspended for the duration of TFR. Operators must check NOTAM (Notice to Airmen) bulletins on AAI website before each flight. Violations during TFR periods attract immediate UAOP suspension.",
        "metadata": {"category": "state_rules", "authority": "DGCA_AAI", "rule": "Temporary_Flight_Restrictions"}
    },

    # ---- INSURANCE & LIABILITY ----
    {
        "id": "dgca_insurance_001",
        "text": "Mandatory insurance requirements for commercial drone delivery: Third-party liability insurance minimum Rs. 10 lakh per incident for drones under 25 kg, Rs. 1 crore for drones 25-150 kg. Hull insurance for the drone itself is recommended but not mandated. Cargo insurance for shipment value must be obtained separately. Insurance certificate must be uploaded to Digital Sky platform before each UAOP renewal.",
        "metadata": {"category": "insurance", "authority": "DGCA_IRDAI", "rule": "Insurance_Requirements"}
    },
]


# ============================================================
# FUNCTION: Get embedding vector for a text
# Same pattern as testing.py — direct REST call
# ============================================================

def get_embedding(text: str) -> np.ndarray:
    """
    Calls TCS GenAI embedding API and returns a numpy vector.
    text: input string to embed
    Returns: numpy float32 array of shape (embedding_dim,)
    """
    url = f"{BASE_URL}/embeddings"
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": EMBEDDING_MODEL,
        "input": text
    }

    response = requests.post(url, headers=headers, json=payload, verify=False)
    response.raise_for_status()
    data = response.json()

    # Convert to float32 numpy array — FAISS requires float32
    return np.array(data["data"][0]["embedding"], dtype=np.float32)


# ============================================================
# FUNCTION: Build and save FAISS index
# ============================================================

def build_faiss_index():
    """
    Embeds all compliance documents and stores them in a FAISS
    flat L2 index (exact nearest-neighbour search).

    WHY FlatL2:
    - Exact search (no approximation) — critical for compliance
    - Fast enough for our small document set (~15 docs)
    - In production with 10,000+ docs, switch to IndexIVFFlat
    """
    print("=" * 60)
    print("  FAISS COMPLIANCE INDEX BUILDER")
    print("=" * 60)

    # Ensure output directory exists
    os.makedirs(FAISS_DIR, exist_ok=True)

    print(f"\n📚 Embedding {len(COMPLIANCE_DOCUMENTS)} compliance documents...")
    print("-" * 60)

    embeddings = []
    doc_store  = []  # Parallel list: doc_store[i] matches embeddings[i]

    for i, doc in enumerate(COMPLIANCE_DOCUMENTS):
        print(f"  [{i+1}/{len(COMPLIANCE_DOCUMENTS)}] {doc['id']} — {doc['text'][:65]}...")

        # Generate embedding for this compliance document
        embedding = get_embedding(doc["text"])
        embeddings.append(embedding)

        # Store text + metadata so we can retrieve it later
        doc_store.append({
            "id":       doc["id"],
            "text":     doc["text"],
            "metadata": doc["metadata"]
        })

    # Stack all embeddings into a 2D numpy array: shape (N, embedding_dim)
    embedding_matrix = np.stack(embeddings)  # e.g. (15, 3072)
    embedding_dim = embedding_matrix.shape[1]

    print(f"\n🔧 Building FAISS FlatL2 index (dim={embedding_dim})...")

    # Create FAISS index
    # IndexFlatL2 = exact L2 distance search (Euclidean)
    # Use IndexFlatIP for cosine similarity (inner product on normalised vecs)
    index = faiss.IndexFlatL2(embedding_dim)

    # Add all embedding vectors to the index
    index.add(embedding_matrix)

    print(f"   ✅ Index built — {index.ntotal} vectors stored")

    # Save FAISS index to disk (binary format)
    faiss.write_index(index, FAISS_INDEX_PATH)
    print(f"   💾 FAISS index saved: {FAISS_INDEX_PATH}")

    # Save document store as JSON (so we can retrieve text by index position)
    with open(FAISS_DOCS_PATH, "w", encoding="utf-8") as f:
        json.dump(doc_store, f, indent=2, ensure_ascii=False)
    print(f"   💾 Document store saved: {FAISS_DOCS_PATH}")

    # ---- VERIFICATION: run a test search ----
    print("\n🔍 Test Search: 'drone weight limit payload restriction'")
    test_vec = get_embedding("drone weight limit payload restriction")
    test_vec = np.expand_dims(test_vec, axis=0)  # shape (1, dim)

    distances, indices = index.search(test_vec, k=3)

    print("   Top 3 compliance matches:")
    for rank, (idx, dist) in enumerate(zip(indices[0], distances[0])):
        doc = doc_store[idx]
        print(f"   {rank+1}. [{doc['metadata']['category']}] {doc['text'][:80]}... (dist: {dist:.4f})")

    print("\n✅ FAISS compliance index build complete!")
    return index, doc_store


# ============================================================
# MAIN EXECUTION
# ============================================================

if __name__ == "__main__":
    build_faiss_index()
