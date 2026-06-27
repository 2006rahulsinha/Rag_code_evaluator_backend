# backend/query.py
import chromadb
import requests
import json
import math
from typing import Generator
from rank_bm25 import BM25Okapi
from config import CHAT_MODEL, CHROMA_PATH, COLLECTION_NAME
from sentence_transformers import CrossEncoder
import re
OLLAMA_URL  = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

def rerank(question: str, chunks: list[dict], top_k: int = 5) -> list[dict]:
    if not chunks:
        return chunks

    pairs = [(question, chunk["content"]) for chunk in chunks]

    scores = reranker.predict(pairs)

    for chunk, score in zip(chunks, scores):
        chunk["rerank_score"] = round(float(score), 4)

    reranked = sorted(chunks, key=lambda x: x["rerank_score"], reverse=True)

    return reranked[:top_k]

def get_collection():
    db = chromadb.PersistentClient(path=CHROMA_PATH)
    return db.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )


def embed_query(question: str) -> list[float]:
    response = requests.post(
        f"{OLLAMA_URL}/api/embeddings",
        json={"model": EMBED_MODEL, "prompt": question}
    )
    response.raise_for_status()
    return response.json()["embedding"]


def vector_retrieve(question: str, top_k: int = 20) -> list[dict]:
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
def tokenize(text: str) -> list[str]:

    tokens = re.findall(r"[a-zA-Z_][a-zA-Z0-9_]*", text.lower())
    return tokens
def bm25_retrieve(question: str, top_k: int = 20) -> list[dict]:
    collection = get_collection()
    all_data   = collection.get(include=["documents", "metadatas"])
    documents  = all_data["documents"]
    metadatas  = all_data["metadatas"]


    tokenized = [tokenize(doc) for doc in documents]
    bm25      = BM25Okapi(tokenized)

    query_tokens = tokenize(question)
    scores       = bm25.get_scores(query_tokens)

    scored = sorted(
        zip(scores, documents, metadatas),
        key=lambda x: x[0],
        reverse=True
    )[:top_k]

    return [
        {
            "content":    doc,
            "file":       meta["file"],
            "line_start": meta["line_start"],
            "line_end":   meta["line_end"],
            "score":      round(float(score), 3),
        }
        for score, doc, meta in scored
    ]



def reciprocal_rank_fusion(
    vector_results: list[dict],
    bm25_results: list[dict],
    k: int = 60,
    top_k: int = 5
) -> list[dict]:

    rrf_scores: dict[str, float] = {}
    chunk_map:  dict[str, dict]  = {}


    for rank, chunk in enumerate(vector_results):
        key = f"{chunk['file']}:{chunk['line_start']}"
        rrf_scores[key] = rrf_scores.get(key, 0) + 1 / (k + rank + 1)
        chunk_map[key]  = chunk

    for rank, chunk in enumerate(bm25_results):
        key = f"{chunk['file']}:{chunk['line_start']}"
        rrf_scores[key] = rrf_scores.get(key, 0) + 1 / (k + rank + 1)
        chunk_map[key]  = chunk

    top_keys = sorted(rrf_scores, key=lambda k: rrf_scores[k], reverse=True)[:top_k]

    results = []
    for key in top_keys:
        chunk = chunk_map[key].copy()
        chunk["score"] = round(rrf_scores[key], 4)
        results.append(chunk)

    return results



def retrieve(question: str, top_k: int = 5) -> list[dict]:
    vector_results = vector_retrieve(question, top_k=20)
    bm25_results   = bm25_retrieve(question, top_k=20)

    fused = reciprocal_rank_fusion(vector_results,bm25_results, top_k=20)
    reranked = rerank(question, fused, top_k=top_k)
    return reranked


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


def query_codebase_stream(question: str) -> Generator:
    chunks = retrieve(question, top_k=5)
    prompt = build_prompt(question, chunks)

    yield f"data: {json.dumps({'type': 'sources', 'sources': chunks})}\n\n"

    with requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": CHAT_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "stream": True,
        },
        stream=True,
    ) as response:
        response.raise_for_status()

        for line in response.iter_lines():
            if not line:
                continue
            data = json.loads(line)
            token = data.get("message", {}).get("content", "")

            if token:
                yield f"data: {json.dumps({'type': 'token', 'token': token})}\n\n"

            if data.get("done"):
                yield f"data: {json.dumps({'type': 'done'})}\n\n"
                break