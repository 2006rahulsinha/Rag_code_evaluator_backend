"""
Quick standalone test for the Cohere rerank API.
Run with: python test_cohere.py

Requires COHERE_API_KEY set in your environment (or .env, if you load it).
"""

import os
from dotenv import load_dotenv

load_dotenv()  # picks up .env in the current directory

import requests

COHERE_API_KEY = os.environ["COHERE_API_KEY"]
COHERE_RERANK_URL = "https://api.cohere.com/v2/rerank"

query = "how do I connect to the database"

documents = [
    "def connect_db(): return psycopg2.connect(DATABASE_URL)",
    "def format_date(d): return d.strftime('%Y-%m-%d')",
    "class DatabaseConnection: def __init__(self, url): self.pool = create_pool(url)",
    "def send_email(to, subject, body): smtp.sendmail(...)",
]

response = requests.post(
    COHERE_RERANK_URL,
    headers={
        "Authorization": f"Bearer {COHERE_API_KEY}",
        "Content-Type": "application/json",
    },
    json={
        "model": "rerank-v3.5",
        "query": query,
        "documents": documents,
        "top_n": len(documents),
    },
)

print("Status code:", response.status_code)
response.raise_for_status()

data = response.json()
print("\nRanked results (best match first):\n")
for r in data["results"]:
    idx = r["index"]
    score = r["relevance_score"]
    print(f"  score={score:.4f}  →  {documents[idx]}")