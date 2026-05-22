# ============================================================
# weather_traffic_agent.py
# PURPOSE: Hybrid Weather Intelligence Agent.
#          1. Uses MCP-style tool access for live/current weather.
#          2. Uses ChromaDB RAG for policy, route advisories,
#             traffic bottlenecks, and historical disruptions.
#
# WHY HYBRID MCP + RAG:
#   - Live weather should come from a tool/API because it changes
#     constantly and must be fresh.
#   - RAG remains valuable for slower-changing knowledge such as
#     route advisories, historical disruption patterns, traffic
#     policies, drone weather thresholds, and mitigation playbooks.
#
# EXAMPLE: Query "monsoon delay in Mumbai" → retrieves
#          documents about NH-48 flooding, drone grounding,
#          and alternative routes automatically.
# ============================================================

import os
import requests
import urllib3

# Suppress SSL warnings for TCS internal endpoint
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

from dotenv import load_dotenv

# Load .env from parent directory
env_path = os.path.join(os.path.dirname(__file__), "..", ".env")
load_dotenv(env_path)

import chromadb
from agents.weather_mcp_tool import get_live_weather_for_route

# ============================================================
# CONFIGURATION
# ============================================================

API_KEY = os.getenv("GENAI_API_KEY")
BASE_URL = os.getenv("GENAI_BASE_URL")
EMBEDDING_MODEL = os.getenv("GENAI_EMBEDDING_MODEL")

# Path to persisted ChromaDB vector store
CHROMA_PATH = os.path.join(os.path.dirname(__file__), "..", "db", "chroma_store")
COLLECTION_NAME = "logistics_knowledge"

# Number of top similar documents to retrieve per query
TOP_K = 4


# ============================================================
# FUNCTION: Get embedding vector for a query string
# Same pattern as testing.py — direct REST call to TCS API
# ============================================================

def get_embedding(text: str) -> list:
    """
    Generates an embedding vector for the given text.
    text: query string to embed
    Returns: list of floats (the embedding vector)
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

    response = requests.post(
        url,
        headers=headers,
        json=payload,
        verify=False  # Required for TCS GenAI internal endpoint
    )
    response.raise_for_status()
    data = response.json()
    return data["data"][0]["embedding"]


# ============================================================
# FUNCTION: Query ChromaDB for relevant documents
# ============================================================

def retrieve_context(query_text: str, filter_type: str = None) -> list[dict]:
    """
    Performs semantic similarity search in ChromaDB.

    query_text: natural language query string
    filter_type: optional metadata filter (e.g., "weather", "traffic", "drone_policy")
    Returns: list of retrieved document dicts with text and metadata
    """
    try:
        # Connect to the persisted ChromaDB instance
        chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
        collection = chroma_client.get_collection(name=COLLECTION_NAME)

        # Generate embedding for the user's query
        query_embedding = get_embedding(query_text)

        # Build optional metadata filter for ChromaDB
        # This narrows results to a specific document type if needed
        where_filter = None
        if filter_type:
            where_filter = {"type": {"$eq": filter_type}}

        # Perform similarity search in ChromaDB
        # n_results: how many top documents to return
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=TOP_K,
            where=where_filter,
            include=["documents", "metadatas", "distances"]
        )

        # Package results into a clean list of dicts
        retrieved = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0]
        ):
            retrieved.append({
                "text": doc,
                "metadata": meta,
                "similarity_score": round(1 - dist, 4)  # Convert distance to similarity
            })

        return retrieved

    except Exception as e:
        print(f"❌ ChromaDB retrieval error: {str(e)}")
        return []


# ============================================================
# FUNCTION: Build enriched context string for the LLM
# ============================================================

def build_rag_context(retrieved_docs: list[dict]) -> str:
    """
    Formats retrieved ChromaDB documents into a structured
    text block that will be injected into the LLM prompt.

    retrieved_docs: list of dicts from retrieve_context()
    Returns: formatted string ready for LLM consumption
    """
    if not retrieved_docs:
        return "No relevant route, traffic, or historical disruption data found."

    context_lines = ["RAG RETRIEVED ROUTE / TRAFFIC / HISTORICAL DISRUPTION INTELLIGENCE:"]

    for i, doc in enumerate(retrieved_docs):
        doc_type = doc["metadata"].get("type", "unknown").upper()
        region = doc["metadata"].get("region", doc["metadata"].get("highway", "General"))
        score = doc["similarity_score"]

        context_lines.append(f"\n[{i+1}] TYPE: {doc_type} | REGION: {region} | Relevance: {score}")
        context_lines.append(f"    {doc['text']}")

    return "\n".join(context_lines)


# ============================================================
# AGENT MAIN FUNCTION: Called by Orchestrator
# ============================================================

def run_weather_traffic_agent(state: dict) -> dict:
    """
    Main entry point for this agent in the LangGraph pipeline.
    Retrieves hybrid weather intelligence:
    - MCP-style live weather observations for current conditions
    - ChromaDB RAG for traffic, route advisories, and historical patterns

    state: LangGraph shared state
    Returns: updated state with rag_context added
    """
    query = state.get("query", "")
    shipment_data = state.get("shipment_data", {})

    print(f"\n🌤️  [WeatherIntelligenceAgent] Running Weather MCP + RAG hybrid retrieval...")

    # Build an enhanced query by combining user query with route info
    # This gives more relevant retrieval than using raw query alone
    if shipment_data:
        origin = shipment_data.get("origin", "")
        destination = shipment_data.get("destination", "")
        mode = shipment_data.get("mode", "")
        enhanced_query = (
            f"{query} route {origin} to {destination} {mode} delivery "
            f"traffic route advisory disruption historical pattern drone threshold"
        )
    else:
        enhanced_query = query

    print(f"   Enhanced query: '{enhanced_query[:100]}'")

    # ---- MCP TOOL CALL: live/current weather ----
    # This behaves like a tool call in an MCP architecture:
    # the agent asks a structured weather tool for current route conditions.
    live_weather = {}
    if shipment_data:
        live_weather = get_live_weather_for_route(
            shipment_data.get("origin", ""),
            shipment_data.get("destination", "")
        )
        print(
            f"   🌦️ Weather MCP: {live_weather.get('route_weather_alert')} "
            f"({live_weather.get('route_weather_risk_score')}/100)"
        )

    # ---- RAG RETRIEVAL: static/semi-static contextual knowledge ----
    # Retrieve relevant documents (traffic + route + historical disruptions + drone constraints)
    retrieved_docs = retrieve_context(enhanced_query)

    # Also do targeted traffic and route searches for more depth
    traffic_docs = retrieve_context(
        f"traffic congestion route advisory {shipment_data.get('origin', '')} {shipment_data.get('destination', '')}",
        filter_type="traffic"
    )
    route_docs = retrieve_context(
        f"route options historical disruption {shipment_data.get('origin', '')} {shipment_data.get('destination', '')}",
        filter_type="route"
    )

    # Combine both retrievals (deduplicate by text)
    seen_texts = set()
    combined_docs = []
    for doc in retrieved_docs + traffic_docs + route_docs:
        if doc["text"] not in seen_texts:
            seen_texts.add(doc["text"])
            combined_docs.append(doc)

    # Build formatted context string for LLM
    rag_context = build_rag_context(combined_docs[:6])  # Max 6 docs to avoid context overflow

    # Merge MCP live weather and RAG knowledge into one downstream context.
    # Downstream agents keep reading "rag_context", so this is backward-compatible.
    live_weather_context = live_weather.get("summary", "LIVE WEATHER MCP OBSERVATIONS: Not available.")
    hybrid_context = (
        f"{live_weather_context}\n\n"
        f"{rag_context}\n\n"
        f"HYBRID INTELLIGENCE NOTE: Live/current weather came from Weather MCP tool access. "
        f"Traffic, route advisories, drone weather policies, and historical disruption patterns came from ChromaDB RAG."
    )

    print(f"   ✅ Retrieved {len(combined_docs)} unique documents")

    # Update shared LangGraph state
    return {
        **state,
        "rag_context": hybrid_context,
        "retrieved_docs": combined_docs,
        "live_weather": live_weather,
        "weather_mcp_summary": live_weather_context
    }
