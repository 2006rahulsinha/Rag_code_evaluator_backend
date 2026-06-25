# backend/query.py
import chromadb
import requests
from config import CHAT_MODEL, CHROMA_PATH, COLLECTION_NAME

OLLAMA_URL  = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"


def get_collection():
    db = chromadb.PersistentClient(path=CHROMA_PATH)
    return db.get_or_create_collection(name=COLLECTION_NAME)


def embed_query(question: str) -> list[float]:
    response = requests.post(
        f"{OLLAMA_URL}/api/embeddings",
        json={
            "model": EMBED_MODEL,
            "prompt": question,
        }
    )
    response.raise_for_status()
    return response.json()["embedding"]


def retrieve(question: str, top_k: int = 5) -> list[dict]:
    collection = get_collection()
    query_vector = embed_query(question)

    results = collection.query(
        query_embeddings=[query_vector],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        chunks.append({
            "content":    doc,
            "file":       meta["file"],
            "line_start": meta["line_start"],
            "line_end":   meta["line_end"],
            "score":      round(1 - dist, 3),
        })

    return chunks


def build_prompt(question: str, chunks: list[dict]) -> str:
    context_blocks = []
    for c in chunks:
        context_blocks.append(
            f"### {c['file']} (lines {c['line_start']}–{c['line_end']})\n"
            f"```\n{c['content']}\n```"
        )
    context = "\n\n".join(context_blocks)

    return f"""You are a helpful code assistant. Answer the user's question using ONLY
the code snippets provided below. Always cite the file and line numbers.
If the answer isn't in the provided code, say so.

{context}

Question: {question}"""


def query_codebase(question: str) -> dict:
    chunks = retrieve(question, top_k=5)
    prompt = build_prompt(question, chunks)

    response = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": CHAT_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
        }
    )
    response.raise_for_status()

    return {
        "answer":  response.json()["message"]["content"],
        "sources": chunks,
    }