# ============================================================
# SETUP GUIDE
# ============================================================

# STEP 1: Create a Virtual Environment (Recommended)
# ------------------------------------------------
# Windows:
#     python -m venv venv
#
# Mac/Linux:
#     python3 -m venv venv


# STEP 2: Activate Virtual Environment
# ------------------------------------------------
# Windows:
#     venv\Scripts\activate
#
# Mac/Linux:
#     source venv/bin/activate


# STEP 3: Install Required Packages
# ------------------------------------------------
# pip install langchain-openai httpx requests certifi numpy urllib3


# STEP 4: Run the Script
# ------------------------------------------------
# python filename.py


# ============================================================
# IMPORT LIBRARIES
# ============================================================

from langchain_openai import ChatOpenAI
import httpx
import requests
import certifi
import numpy as np
import urllib3

# Disable SSL warning messages
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


# ============================================================
# CONFIGURATION
# ============================================================

# Your API Key
# IMPORTANT:
# Never share your API key publicly
api_key = "sk-YJj6zrpKBa6uPtgtWrWfcA"

# Base URL of your AI service
BASE_URL = "https://genailab.tcs.in/v1"

# Embedding model name
EMBEDDING_MODEL = "azure/genailab-maas-text-embedding-3-large"


# ============================================================
# CREATE HTTP CLIENT
# ============================================================

# verify=False bypasses SSL verification
# Use only for testing/development
client = httpx.Client(verify=False)


# ============================================================
# INITIALIZE LLM (LANGCHAIN)
# ============================================================

llm = ChatOpenAI(
    base_url=BASE_URL,
    model="genailab-maas-gpt-35-turbo",
    api_key=api_key,
    http_client=client
)


# ============================================================
# FUNCTION: GET TEXT EMBEDDING
# ============================================================

def get_embedding(text):

    # Embedding API endpoint
    url = f"{BASE_URL}/embeddings"

    print("Aravinth URL:", url)

    # API headers
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    # Request payload
    payload = {
        "model": EMBEDDING_MODEL,
        "input": text
    }

    try:
        # Send POST request
        response = requests.post(
            url,
            headers=headers,
            json=payload,
            verify=False
        )

        # Raise error if request fails
        response.raise_for_status()

        # Convert response to JSON
        data = response.json()

        # Return embedding vector
        return data["data"][0]["embedding"]

    except requests.exceptions.RequestException as e:
        print("❌ Embedding API Error:", str(e))
        raise


# ============================================================
# FUNCTION: COSINE SIMILARITY
# ============================================================

def cosine_similarity(a, b):

    #print("Aravinth a:", a)

    # Convert lists into numpy arrays
    a = np.array(a)
    b = np.array(b)

    # Cosine similarity formula
    similarity = np.dot(a, b) / (
        np.linalg.norm(a) * np.linalg.norm(b)
    )

    return similarity


# ============================================================
# TEST LLM RESPONSE
# ============================================================
print("Aravinth 1")
print("================================================")
print("TESTING LLM RESPONSE")
print("================================================")

response = llm.invoke("Tell me about yourself")
print("Aravinth 2")
print(response.content)


# ============================================================
# TEST EMBEDDINGS
# ============================================================

text1 = "LangChain is a framework for developing language model applications."

text2 = "LangChain is a framework for developing language model applications."


print("\n================================================")
print("GENERATING EMBEDDINGS")
print("================================================")

# Generate embeddings
embedding1 = get_embedding(text1)
print("Aravinth 3.1")
embedding2 = get_embedding(text2)
print("Aravinth 3.2")
print("✅ Embeddings generated successfully")


# ============================================================
# CALCULATE SIMILARITY
# ============================================================
print("Aravinth 4")
similarity = cosine_similarity(embedding1, embedding2)
print("Aravinth 5")
print("\n================================================")
print("SIMILARITY RESULT")
print("================================================")

print(f"Cosine Similarity: {similarity:.4f}")


# ============================================================
# EXPECTED OUTPUT
# ============================================================
#
# 1. AI model response
# 2. Embeddings generated successfully
# 3. Cosine similarity score
#
# Example:
# Cosine Similarity: 0.92
#
# Higher score = more similar meaning
# Lower score = less similar meaning
#
# ============================================================