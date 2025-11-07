# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy",
#   "requests"
# ]
# ///
import os
import base64
import requests
import numpy as np

# Read API key from environment
JINA_API_KEY = os.environ.get("JINA_API_KEY")
if not JINA_API_KEY:
    raise ValueError("JINA_API_KEY not found in environment variables")


# ------------------------------
# 1️⃣ Setup
# ------------------------------ # replace with your real key
url = "https://api.jina.ai/v1/embeddings"
model = "jina-clip-v2"

# ------------------------------
# 2️⃣ Read & Encode the Image
# ------------------------------
with open("mona.webp", "rb") as f:  # replace with your image path
    img_base64 = base64.b64encode(f.read()).decode("utf-8")

# ------------------------------
# 3️⃣ Prepare the Request
# ------------------------------
payload = {
    "model": model,
    "input": [
        {"text": "Гипотеза Римана и её обобщения"},
        {"image": img_base64}
    ]
}

headers = {
    "Authorization": f"Bearer {JINA_API_KEY}",
    "Content-Type": "application/json"
}

# ------------------------------
# 4️⃣ Send the Request
# ------------------------------
response = requests.post(url, headers=headers, json=payload)
data = response.json()

# ------------------------------
# 5️⃣ Extract the Embeddings
# ------------------------------
emb_text = np.array(data["data"][0]["embedding"])
emb_image = np.array(data["data"][1]["embedding"])

# ------------------------------
# 6️⃣ Compute Cosine Similarity (Dot Product)
# ------------------------------
similarity = float(np.dot(emb_text, emb_image))

print(f"Cosine similarity: {similarity:.4f}")
