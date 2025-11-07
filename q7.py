# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "fastapi",
#   "uvicorn",
#   "httpx",
#   "numpy"
# ]
# ///

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import numpy as np
import httpx
import os

# -----------------------------
# Initialize FastAPI app
# -----------------------------
app = FastAPI(title="InfoCore Similarity Service")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # allow all origins
    allow_methods=["*"],  # allow all methods
    allow_headers=["*"],  # allow all headers
)

# -----------------------------
# Request model
# -----------------------------
class SimilarityRequest(BaseModel):
    docs: List[str]
    query: str

# -----------------------------
# Cosine similarity helper
# -----------------------------
def cosine_similarity(vec1, vec2):
    v1 = np.array(vec1)
    v2 = np.array(vec2)
    return float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))

# -----------------------------
# POST /similarity endpoint
# -----------------------------
@app.post("/similarity")
async def compute_similarity(request: SimilarityRequest):
    docs = request.docs
    query = request.query

    # Read AIPipe token from environment variable
    token = os.environ.get("OPENAI_API_KEY")
    if not token:
        raise HTTPException(status_code=401, detail="AIPIPE_TOKEN not set in environment")

    url = "https://aipipe.org/openai/v1/embeddings"
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }

    # Prepare payload: all docs + query
    inputs = docs + [query]
    payload = {
        "model": "text-embedding-3-small",
        "input": inputs
    }

    try:
        async with httpx.AsyncClient() as client:
            response = await client.post(url, headers=headers, json=payload)
            data = response.json()

        if "data" not in data:
            raise HTTPException(status_code=500, detail=f"Embedding API error: {data}")

        embeddings = [item["embedding"] for item in data["data"]]
        doc_embeddings = embeddings[:-1]
        query_embedding = embeddings[-1]

        # Compute similarities
        scores = [cosine_similarity(query_embedding, emb) for emb in doc_embeddings]
        ranked_indices = np.argsort(scores)[::-1]
        top_matches = [docs[i] for i in ranked_indices[:3]]

        # Ensure exactly 3 matches
        while len(top_matches) < 3:
            top_matches.append(None)  # or "" if you prefer

        return {"matches": top_matches}

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

# -----------------------------
# Run server for local testing
# -----------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
