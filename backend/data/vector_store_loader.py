# ============================================================
# vector_store_loader.py
# PURPOSE: Loads weather, traffic, and route disruption
#          knowledge documents into ChromaDB as vector embeddings.
#
# WHY ChromaDB: Open-source, runs locally (no external service),
#               persists to disk, integrates seamlessly with LangChain.
#
# WHY Embeddings: Instead of exact keyword search, embeddings allow
#                 semantic similarity search. "Heavy rain" and
#                 "monsoon flooding" will both match a query about
#                 "bad weather" because they are semantically close.
#
# DATA: We use synthetic/curated documents about Indian weather
#       patterns, traffic corridors, and drone flight constraints.
#       In production, this would ingest live APIs.
# ============================================================

import os
import sys
import requests
import json
import urllib3

# Suppress SSL warnings (needed for TCS GenAI endpoint)
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Load environment variables from .env file
from dotenv import load_dotenv

# Build path to .env file (one level up from data/ folder)
env_path = os.path.join(os.path.dirname(__file__), "..", ".env")
load_dotenv(env_path)

# ChromaDB: local vector database client
import chromadb
from chromadb.config import Settings

# ============================================================
# CONFIGURATION
# ============================================================

# Read API credentials from environment variables (secure)
API_KEY = os.getenv("GENAI_API_KEY")
BASE_URL = os.getenv("GENAI_BASE_URL")
EMBEDDING_MODEL = os.getenv("GENAI_EMBEDDING_MODEL")

# Path where ChromaDB will persist its files on disk
CHROMA_PATH = os.path.join(os.path.dirname(__file__), "..", "db", "chroma_store")

# ChromaDB collection name (like a "table" in vector space)
COLLECTION_NAME = "logistics_knowledge"


# ============================================================
# KNOWLEDGE DOCUMENTS
# Purpose: These simulate the unstructured data that would
# come from weather APIs, traffic reports, and route databases.
# Each document has metadata tags for filtering during retrieval.
# ============================================================

KNOWLEDGE_DOCUMENTS = [

    # ---- WEATHER DOCUMENTS ----
    {
        "id": "weather_001",
        "text": "Heavy monsoon activity is expected along the Mumbai-Pune corridor during June-September. NH-48 experiences frequent waterlogging. Road shipments face delays of 4-8 hours. Drone flights are grounded when wind speeds exceed 40 km/h.",
        "metadata": {"type": "weather", "region": "Mumbai-Pune", "season": "monsoon", "severity": "high"}
    },
    {
        "id": "weather_002",
        "text": "Delhi NCR experiences dense fog from December to February. Visibility drops below 50 meters causing airport closures. Air freight and drone deliveries are suspended. Road shipments experience 6-12 hour delays on NH-44.",
        "metadata": {"type": "weather", "region": "Delhi-NCR", "season": "winter", "severity": "high"}
    },
    {
        "id": "weather_003",
        "text": "Cyclone warnings in the Bay of Bengal affect Chennai and Kolkata ports. Maritime and road freight along the eastern coast is disrupted. Shipments may be held at Hyderabad hub for 24-48 hours during cyclone season (October-November).",
        "metadata": {"type": "weather", "region": "Eastern-Coast", "season": "cyclone", "severity": "critical"}
    },
    {
        "id": "weather_004",
        "text": "Rajasthan and Gujarat experience extreme heat (45-50°C) in May-June. Temperature-sensitive cargo requires refrigerated transport. Road delays minimal but cargo integrity risk is high. Drone batteries degrade faster above 42°C.",
        "metadata": {"type": "weather", "region": "Rajasthan-Gujarat", "season": "summer", "severity": "medium"}
    },
    {
        "id": "weather_005",
        "text": "Northeast India (Assam, Meghalaya) receives extremely heavy rainfall (June-September). NH-27 and NH-17 are prone to landslides. All road freight is rerouted via Siliguri corridor, adding 8-12 hours. Drone flights strictly prohibited.",
        "metadata": {"type": "weather", "region": "Northeast-India", "season": "monsoon", "severity": "critical"}
    },
    {
        "id": "weather_006",
        "text": "Bangalore and Chennai experience moderate rain from October-December (Northeast Monsoon). Minor flooding in low-lying areas. Road delays of 1-3 hours expected. Drone deliveries are feasible with reduced payload during light rain.",
        "metadata": {"type": "weather", "region": "South-India", "season": "northeast_monsoon", "severity": "low"}
    },

    # ---- TRAFFIC DOCUMENTS ----
    {
        "id": "traffic_001",
        "text": "NH-44 (Delhi to Chennai) experiences chronic congestion near Nagpur junction. Peak hours: 8am-10am and 5pm-8pm. Average delay: 2-4 hours. Construction work between Bhopal and Nagpur reduces road to single lane until Q3 2026.",
        "metadata": {"type": "traffic", "highway": "NH-44", "region": "Delhi-Chennai", "severity": "medium"}
    },
    {
        "id": "traffic_002",
        "text": "Mumbai-Pune Expressway (NH-48) experiences heavy truck traffic on weekends and month-end. Toll plaza bottlenecks at Khopoli cause 1-2 hour delays. Last-mile delivery in Mumbai city center averages 3 hours due to one-way restrictions.",
        "metadata": {"type": "traffic", "highway": "NH-48", "region": "Mumbai-Pune", "severity": "medium"}
    },
    {
        "id": "traffic_003",
        "text": "Bengaluru Outer Ring Road faces severe congestion during weekday peak hours (8am-11am, 5pm-9pm). Average speed drops to 10 km/h. Delivery trucks banned inside Bengaluru city limits 7am-11am and 4pm-8pm. Drone delivery is the preferred last-mile option in Bengaluru.",
        "metadata": {"type": "traffic", "highway": "ORR-Bangalore", "region": "Bangalore", "severity": "high"}
    },
    {
        "id": "traffic_004",
        "text": "Delhi-Jaipur NH-48 has improved significantly post-expressway widening. Average transit time: 5 hours. Minor delays during festival seasons (Diwali, Holi) due to increased vehicle volume. No major construction activities reported.",
        "metadata": {"type": "traffic", "highway": "NH-48", "region": "Delhi-Jaipur", "severity": "low"}
    },
    {
        "id": "traffic_005",
        "text": "Kolkata port area congestion is severe during import-export peak seasons. NH-12 and NH-16 experience daily jams. Average dwell time at Kolkata port: 4-6 hours. Recommend scheduling pickups before 7am or after 9pm to avoid gridlock.",
        "metadata": {"type": "traffic", "highway": "NH-16", "region": "Kolkata", "severity": "high"}
    },

    # ---- DRONE OPERATIONS DOCUMENTS ----
    {
        "id": "drone_001",
        "text": "Drone delivery operations are approved under DGCA (India) for packages up to 25 kg and distances up to 100 km in rural areas and 50 km in urban areas. No-fly zones include 5 km radius around airports, military installations, and government buildings.",
        "metadata": {"type": "drone_policy", "authority": "DGCA", "country": "India"}
    },
    {
        "id": "drone_002",
        "text": "DroneX fleet operates hexacopter drones with payload capacity of 15 kg and range of 80 km per charge. Charging stations are available at major logistics hubs: Delhi, Mumbai, Bangalore, Hyderabad, Chennai. Average delivery time: 45 minutes for 50 km urban route.",
        "metadata": {"type": "drone_fleet", "operator": "DroneX", "max_payload_kg": "15", "range_km": "80"}
    },
    {
        "id": "drone_003",
        "text": "Drone flights are prohibited during: wind speed > 40 km/h, rainfall > 5 mm/hour, fog with visibility < 500m, temperature > 45°C or < 5°C, and at night (sunset to sunrise) unless BVLOS approval is granted. Operators must file flight plan 2 hours before departure.",
        "metadata": {"type": "drone_constraints", "authority": "DGCA"}
    },
    {
        "id": "drone_004",
        "text": "Drone delivery is most cost-effective for last-mile delivery in urban areas where road congestion is high. Cost comparison: Drone delivery costs Rs. 45/km vs Road delivery at Rs. 28/km, but drone is 3x faster in congested cities. Break-even point is when road delay exceeds 2 hours.",
        "metadata": {"type": "drone_economics", "comparison": "drone_vs_road"}
    },
    {
        "id": "drone_005",
        "text": "Hybrid delivery model: For shipments over 100 km, use air freight or road to the nearest hub, then switch to drone for last-mile delivery (typically 10-30 km). This model reduces total delivery time by 40-60% in metro cities compared to pure road delivery.",
        "metadata": {"type": "drone_strategy", "model": "hybrid_delivery"}
    },

    # ---- ROUTE OPTIMIZATION DOCUMENTS ----
    {
        "id": "route_001",
        "text": "Mumbai to Delhi route options: (1) Road via NH-48 + NH-44: 1,400 km, ~22 hours. (2) Air: Chhatrapati Shivaji Airport to IGI Airport, 2.5 hours + 2 hour ground time. (3) Rail: Rajdhani Express, 16 hours. Recommended for urgent: Air + Drone last-mile.",
        "metadata": {"type": "route", "origin": "Mumbai", "destination": "Delhi"}
    },
    {
        "id": "route_002",
        "text": "Bangalore to Chennai route options: (1) Road via NH-48: 350 km, 6-8 hours. (2) Air: Kempegowda Airport to Chennai Airport, 1 hour + 2 hours ground. (3) Rail: Shatabdi Express, 5 hours. For packages under 15 kg and good weather: Drone relay via Vellore hub.",
        "metadata": {"type": "route", "origin": "Bangalore", "destination": "Chennai"}
    },
    {
        "id": "route_003",
        "text": "Kolkata to Hyderabad route: Road via NH-16 + NH-65: 1,600 km, ~28 hours. Air recommended for time-sensitive cargo. No direct drone route due to distance. Recommend Air freight with road last-mile or drone in Hyderabad city.",
        "metadata": {"type": "route", "origin": "Kolkata", "destination": "Hyderabad"}
    },

    # ---- OPERATIONAL DISRUPTION DOCUMENTS ----
    {
        "id": "disruption_001",
        "text": "Fuel price hikes and trucker strikes have historically caused 48-72 hour disruptions on all-India road freight networks. Risk is highest in October-November and March. Recommend maintaining 20% buffer inventory at regional hubs during these months.",
        "metadata": {"type": "disruption", "cause": "trucker_strike", "severity": "high"}
    },
    {
        "id": "disruption_002",
        "text": "Border crossing at Attari (India-Pakistan) and Petrapole (India-Bangladesh) experience 6-12 hour delays during heightened security alerts. Cross-border shipments should be planned with 24-hour buffer. Air freight bypasses land border congestion entirely.",
        "metadata": {"type": "disruption", "cause": "border_security", "severity": "medium"}
    },
    {
        "id": "disruption_003",
        "text": "Festival seasons (Diwali, Eid, Christmas, New Year) cause 30-50% surge in parcel volume. Last-mile delivery times double. Pre-positioning inventory at destination hubs 7 days before festivals is recommended. Drone fleet capacity must be increased by 40% during festive period.",
        "metadata": {"type": "disruption", "cause": "festival_surge", "severity": "medium"}
    },
]


# ============================================================
# FUNCTION: Get embedding vector from TCS GenAI API
# Uses direct REST call (same pattern as testing.py)
# ============================================================

def get_embedding(text: str) -> list:
    """
    Calls the TCS GenAI embedding API and returns a vector.
    text: the string to embed
    Returns: list of floats representing the embedding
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

    try:
        response = requests.post(
            url,
            headers=headers,
            json=payload,
            verify=False  # Skip SSL verification for TCS internal endpoint
        )
        response.raise_for_status()
        data = response.json()
        return data["data"][0]["embedding"]

    except requests.exceptions.RequestException as e:
        print(f"❌ Embedding API Error: {str(e)}")
        raise


# ============================================================
# FUNCTION: Load all documents into ChromaDB
# ============================================================

def load_vector_store():
    """
    Main function: generates embeddings for all knowledge
    documents and stores them in ChromaDB for later retrieval.
    """
    print("=" * 60)
    print("  VECTOR STORE LOADER - ChromaDB Initialization")
    print("=" * 60)

    # Ensure the chroma store directory exists
    os.makedirs(CHROMA_PATH, exist_ok=True)

    # Initialize ChromaDB client with persistent storage
    # PersistentClient saves data to disk so it survives restarts
    chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)

    # Delete existing collection if it exists (fresh reload)
    try:
        chroma_client.delete_collection(name=COLLECTION_NAME)
        print(f"🗑️  Existing collection '{COLLECTION_NAME}' deleted for fresh load.")
    except Exception:
        pass  # Collection didn't exist yet, that's fine

    # Create a new collection
    # ChromaDB stores: text content, vector embeddings, and metadata
    collection = chroma_client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}  # Use cosine similarity for search
    )

    print(f"\n📚 Loading {len(KNOWLEDGE_DOCUMENTS)} documents into ChromaDB...")
    print("-" * 60)

    # Loop through each document and embed it
    for i, doc in enumerate(KNOWLEDGE_DOCUMENTS):
        print(f"  [{i+1}/{len(KNOWLEDGE_DOCUMENTS)}] Embedding: {doc['id']} - {doc['text'][:60]}...")

        # Generate embedding vector for this document's text
        embedding_vector = get_embedding(doc["text"])

        # Add document to ChromaDB collection
        # ChromaDB stores: ID, embedding, original text, metadata
        collection.add(
            ids=[doc["id"]],                # Unique identifier
            embeddings=[embedding_vector],   # Vector representation
            documents=[doc["text"]],         # Original text (for retrieval)
            metadatas=[doc["metadata"]]      # Tags for filtering
        )

    print(f"\n✅ All {len(KNOWLEDGE_DOCUMENTS)} documents loaded into ChromaDB!")
    print(f"📁 Persisted at: {CHROMA_PATH}")

    # Verify: run a test semantic search
    print("\n🔍 Test Semantic Search: 'monsoon delay risk Mumbai'")
    test_embedding = get_embedding("monsoon delay risk Mumbai")
    results = collection.query(
        query_embeddings=[test_embedding],
        n_results=3,
        include=["documents", "metadatas", "distances"]
    )

    print("  Top 3 matching documents:")
    for j, (doc_text, meta, dist) in enumerate(zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    )):
        print(f"  {j+1}. [{meta['type']}] {doc_text[:80]}... (distance: {dist:.4f})")

    return collection


# ============================================================
# MAIN EXECUTION
# ============================================================

if __name__ == "__main__":
    load_vector_store()
    print("\n✅ Vector store initialization complete!")
