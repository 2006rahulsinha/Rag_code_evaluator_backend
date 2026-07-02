# backend/query.py
import requests
import json
import os
from typing import Generator
from rank_bm25 import BM25Okapi
from config import CHAT_MODEL
import re
from scipy.special import expit
from ingest import _ensure_nomic_login
from nomic import embed

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_API_KEY = os.environ["GROQ_API_KEY"]
COHERE_API_KEY = os.environ["COHERE_API_KEY"]
COHERE_RERANK_URL = "https://api.cohere.com/v2/rerank"
_bm25_cache = {}
TEST_FILE_PATTERNS = ("test_", "tests\\", "tests/", "/test/", "\\test\\", "_test.py")


def _is_test_file(filepath: str) -> bool:
    return any(p in filepath for p in TEST_FILE_PATTERNS)


def _groq_headers() -> dict:
    return {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }


def rerank(question: str, chunks: list[dict], top_k: int = 5, threshold: float = 0.3) -> list[dict]:
    if not chunks:
        return chunks

    question_lower = question.lower()
    asking_about_tests = any(
        w in question_lower for w in ("test", "pytest", "unittest", "fixture", "mock")
    )
    if not asking_about_tests:
        non_test = [c for c in chunks if not _is_test_file(c["file"])]
        if non_test:
            chunks = non_test

    documents = [c["child_content"] for c in chunks]

    response = requests.post(
        COHERE_RERANK_URL,
        headers={
            "Authorization": f"Bearer {COHERE_API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": "rerank-v3.5",
            "query": question,
            "documents": documents,
            "top_n": len(documents),
        },
    )
    response.raise_for_status()
    results = response.json()["results"]  # each: {"index": int, "relevance_score": float}

    for r in results:
        chunk = chunks[r["index"]]
        chunk["rerank_score"] = round(r["relevance_score"], 4)

    reranked = sorted(chunks, key=lambda x: x.get("rerank_score", 0), reverse=True)
    filtered = [c for c in reranked if c.get("rerank_score", 0) > threshold]
    return filtered[:top_k] if filtered else reranked[:1]


def analyze_rerank_thresholds(eval_samples: list[dict]):
    relevant_scores = []
    irrelevant_scores = []

    for sample in eval_samples:
        question = sample["question"]
        chunks = sample["chunks"]
        relevant_files = sample["relevant_files"]

        pairs = [(question, c["child_content"]) for c in chunks]
        raw_scores = reranker.predict(pairs)
        scores = expit(raw_scores)

        for c, score in zip(chunks, scores):
            normalized_file = c["file"].replace("\\", "/").lower()
            is_relevant = any(exp in normalized_file for exp in relevant_files)
            if is_relevant:
                relevant_scores.append(score)
            else:
                irrelevant_scores.append(score)

    import numpy as np
    print(f"Relevant chunks   (n={len(relevant_scores)}): "
          f"mean={np.mean(relevant_scores):.3f}, "
          f"p10={np.percentile(relevant_scores, 10):.3f}, "
          f"p50={np.percentile(relevant_scores, 50):.3f}")
    print(f"Irrelevant chunks (n={len(irrelevant_scores)}): "
          f"mean={np.mean(irrelevant_scores):.3f}, "
          f"p90={np.percentile(irrelevant_scores, 90):.3f}, "
          f"p50={np.percentile(irrelevant_scores, 50):.3f}")

    for t in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
        tp = sum(1 for s in relevant_scores if s > t)
        fp = sum(1 for s in irrelevant_scores if s > t)
        fn = sum(1 for s in relevant_scores if s <= t)
        precision = tp / (tp + fp) if (tp + fp) else 0
        recall    = tp / (tp + fn) if (tp + fn) else 0
        print(f"threshold={t:.1f}  precision={precision:.3f}  recall={recall:.3f}")


def embed_query(question: str) -> list[float]:
    _ensure_nomic_login()
    output = embed.text(
        texts=[question],
        model="nomic-embed-text-v1.5",
        task_type="search_query",
        dimensionality=768,
    )
    return output["embeddings"][0]


def vector_retrieve(question: str, user_id: str, top_k: int = 12) -> list[dict]:
    from db import supabase
    query_vector = embed_query(question)
    result = supabase.rpc("match_chunks", {
        "query_embedding": query_vector,
        "match_user_id": user_id,
        "match_count": top_k,
    }).execute()

    return [
        {
            "child_content": row["child_content"],
            "parent_content": row["parent_content"],
            "file": row["file"],
            "line_start": row["line_start"],
            "line_end": row["line_end"],
            "parent_start": row["parent_start"],
            "parent_end": row["parent_end"],
            "score": round(row["similarity"], 3),
        }
        for row in result.data
    ]


def tokenize(text: str) -> list[str]:
    tokens = []
    for word in re.findall(r"[a-zA-Z_][a-zA-Z0-9_]*", text):
        tokens.append(word.lower())

        parts = [p for p in word.split("_") if p]
        if len(parts) > 1:
            tokens.extend(p.lower() for p in parts)

        camel_parts = re.findall(r'[A-Z]?[a-z]+|[A-Z]+(?=[A-Z]|$)', word)
        if len(camel_parts) > 1:
            tokens.extend(p.lower() for p in camel_parts)

    return tokens


def _get_bm25_index(user_id: str):
    from db import supabase
    global _bm25_cache

    count_result = supabase.table("code_chunks").select("id", count="exact").eq("user_id", user_id).execute()
    current_count = count_result.count

    cached = _bm25_cache.get(user_id)
    if cached is not None and cached[3] == current_count:
        return cached[0], cached[1], cached[2]

    all_data = supabase.table("code_chunks").select(
        "child_content, parent_content, file, line_start, line_end, parent_start, parent_end"
    ).eq("user_id", user_id).execute()

    documents = [row["child_content"] for row in all_data.data]
    metadatas = all_data.data
    tokenized = [tokenize(doc) for doc in documents]
    bm25      = BM25Okapi(tokenized)

    _bm25_cache[user_id] = (bm25, documents, metadatas, current_count)
    print(f"  [bm25] rebuilt index for user {user_id} ({current_count} docs)")
    return bm25, documents, metadatas


def bm25_retrieve(question: str, user_id: str, top_k: int = 12) -> list[dict]:
    bm25, documents, metadatas = _get_bm25_index(user_id)
    query_tokens = tokenize(question)
    scores       = bm25.get_scores(query_tokens)

    scored = sorted(
        zip(scores, documents, metadatas),
        key=lambda x: x[0],
        reverse=True
    )[:top_k]

    return [
        {
            "child_content":  doc,
            "parent_content": meta.get("parent_content", doc),
            "file":           meta["file"],
            "line_start":     meta["line_start"],
            "line_end":       meta["line_end"],
            "parent_start":   meta.get("parent_start", meta["line_start"]),
            "parent_end":     meta.get("parent_end",   meta["line_end"]),
            "score":          round(float(score), 3),
        }
        for score, doc, meta in scored
    ]


def reciprocal_rank_fusion(
    vector_results: list[dict],
    bm25_results:   list[dict],
    k:              int   = 60,
    top_k:          int   = 10,
    vector_weight:  float = 0.4,
    bm25_weight:    float = 0.6,
) -> list[dict]:

    rrf_scores: dict[str, float] = {}
    chunk_map:  dict[str, dict]  = {}

    for rank, chunk in enumerate(vector_results):
        key = f"{chunk['file']}:{chunk['line_start']}"
        rrf_scores[key] = rrf_scores.get(key, 0) + vector_weight / (k + rank + 1)
        chunk_map[key]  = chunk

    for rank, chunk in enumerate(bm25_results):
        key = f"{chunk['file']}:{chunk['line_start']}"
        rrf_scores[key] = rrf_scores.get(key, 0) + bm25_weight / (k + rank + 1)
        chunk_map[key]  = chunk

    top_keys = sorted(rrf_scores, key=lambda k: rrf_scores[k], reverse=True)[:top_k]

    results = []
    for key in top_keys:
        chunk          = chunk_map[key].copy()
        chunk["score"] = round(rrf_scores[key], 4)
        results.append(chunk)

    return results


def contextualize_query(question: str, history: list[dict]) -> str:
    if not history:
        return question

    recent       = history[-6:]
    history_text = ""
    for msg in recent:
        role    = "User" if msg["role"] == "user" else "Assistant"
        content = msg["content"][:300] + "..." if len(msg["content"]) > 300 else msg["content"]
        history_text += f"{role}: {content}\n"

    contextualize_prompt = f"""Given this conversation history:
{history_text}

Rewrite this follow-up question as a standalone question that makes sense
without the conversation history. Only rewrite if needed — if the question
already makes sense alone, return it unchanged. Return ONLY the rewritten
question, nothing else.

Follow-up question: {question}
Standalone question:"""

    response = requests.post(
        GROQ_API_URL,
        headers=_groq_headers(),
        json={
            "model": CHAT_MODEL,
            "messages": [{"role": "user", "content": contextualize_prompt}],
            "stream": False,
            "reasoning_effort": "low",
        },
    )
    response.raise_for_status()
    rewritten = response.json()["choices"][0]["message"]["content"].strip()

    if (
        not rewritten
        or len(rewritten) > len(question) * 3
        or "\n" in rewritten
    ):
        print(f"  [contextualize] rewrite looked bad, using original question")
        return question

    print(f"  [contextualized] '{question}' → '{rewritten}'")
    return rewritten


def build_prompt_with_history(
    question: str,
    chunks:   list[dict],
    history:  list[dict],
) -> list[dict]:

    system_prompt = """You are an expert code assistant analyzing a Python codebase.
Answer questions using ONLY the provided code snippets below.
Do not use any outside knowledge or make assumptions beyond what the code shows.
Always cite exact file names and line numbers.
If the answer is NOT clearly present in the provided snippets, say exactly:
"The relevant code was not retrieved — try rephrasing your question."
Do not guess or fill in gaps."""

    context_blocks = []
    for c in chunks:
        llm_content = c.get("child_content")
        line_start  = c["line_start"]
        line_end    = c["line_end"]
        context_blocks.append(
            f"### {c['file']} (lines {line_start}–{line_end})\n"
            f"```\n{llm_content}\n```"
        )
    context = "\n\n".join(context_blocks)

    messages = [{"role": "system", "content": system_prompt}]

    history_user_only = [m for m in history[-6:] if m["role"] == "user"]
    messages.extend(history_user_only)

    messages.append({
        "role":    "user",
        "content": f"Here is relevant code from the codebase:\n\n{context}\n\nQuestion: {question}",
    })

    return messages


def retrieve(question: str, user_id: str, top_k: int = 3) -> list[dict]:
    return multi_query_retrieve(question, user_id, top_k=top_k)


def build_prompt(question: str, chunks: list[dict]) -> str:
    context_blocks = []
    for c in chunks:
        llm_content = c.get("parent_content", c["child_content"])
        line_start  = c.get("parent_start", c["line_start"])
        line_end    = c.get("parent_end",   c["line_end"])
        context_blocks.append(
            f"### {c['file']} (lines {line_start}–{line_end})\n"
            f"```\n{llm_content}\n```"
        )
    context = "\n\n".join(context_blocks)

    return f"""You are an expert code assistant. You MUST answer using ONLY
the code snippets below. Do not use any outside knowledge.
If the answer is in the code, explain it clearly with file and line citations.
If the answer is NOT in the provided snippets, say exactly:
"The relevant code was not retrieved — try rephrasing your question."
Do not guess or fill in gaps.

{context}

Question: {question}
Answer:"""


def query_codebase(question: str, user_id: str) -> dict:
    chunks = retrieve(question, user_id, top_k=5)
    prompt = build_prompt(question, chunks)

    response = requests.post(
        GROQ_API_URL,
        headers=_groq_headers(),
        json={
            "model": CHAT_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "reasoning_effort": "low",
        },
    )
    response.raise_for_status()

    return {
        "answer": response.json()["choices"][0]["message"]["content"],
        "sources": chunks,
    }


def query_codebase_stream(question: str, user_id: str) -> Generator:
    chunks = retrieve(question, user_id, top_k=5)
    prompt = build_prompt(question, chunks)

    yield f"data: {json.dumps({'type': 'sources', 'sources': chunks})}\n\n"

    with requests.post(
        GROQ_API_URL,
        headers=_groq_headers(),
        json={
            "model": CHAT_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "stream": True,
            "reasoning_effort": "low",
        },
        stream=True,
    ) as response:
        response.raise_for_status()

        for line in response.iter_lines():
            if not line:
                continue
            decoded = line.decode("utf-8")
            if not decoded.startswith("data: "):
                continue

            payload = decoded[len("data: "):]
            if payload.strip() == "[DONE]":
                yield f"data: {json.dumps({'type': 'done'})}\n\n"
                break

            try:
                data = json.loads(payload)
            except json.JSONDecodeError:
                continue

            delta = data.get("choices", [{}])[0].get("delta", {})
            token = delta.get("content", "")

            if token:
                yield f"data: {json.dumps({'type': 'token', 'token': token})}\n\n"


def query_with_memory(question: str, history: list[dict], user_id: str) -> dict:
    standalone_question = contextualize_query(question, history)
    chunks   = retrieve(standalone_question, user_id, top_k=5)
    messages = build_prompt_with_history(question, chunks, history)

    response = requests.post(
        GROQ_API_URL,
        headers=_groq_headers(),
        json={
            "model": CHAT_MODEL,
            "messages": messages,
            "stream": False,
            "reasoning_effort": "low",
        },
    )
    response.raise_for_status()

    return {
        "answer": response.json()["choices"][0]["message"]["content"],
        "sources": chunks,
        "contextualized_query": standalone_question,
    }


def query_with_memory_stream(question: str, history: list[dict], user_id: str) -> Generator:
    standalone_question = contextualize_query(question, history)
    chunks = retrieve(standalone_question, user_id, top_k=5)

    yield f"data: {json.dumps({'type': 'sources', 'sources': chunks, 'contextualized_query': standalone_question})}\n\n"

    messages = build_prompt_with_history(question, chunks, history)

    with requests.post(
        GROQ_API_URL,
        headers=_groq_headers(),
        json={
            "model": CHAT_MODEL,
            "messages": messages,
            "stream": True,
            "reasoning_effort": "low",
        },
        stream=True,
    ) as response:
        response.raise_for_status()

        for line in response.iter_lines():
            if not line:
                continue
            decoded = line.decode("utf-8")
            if not decoded.startswith("data: "):
                continue

            payload = decoded[len("data: "):]
            if payload.strip() == "[DONE]":
                yield f"data: {json.dumps({'type': 'done'})}\n\n"
                break

            try:
                data = json.loads(payload)
            except json.JSONDecodeError:
                continue

            delta = data.get("choices", [{}])[0].get("delta", {})
            token = delta.get("content", "")

            if token:
                yield f"data: {json.dumps({'type': 'token', 'token': token})}\n\n"


def expand_query(question: str) -> list[str]:
    prompt = f"""You are helping improve a code search system.
Generate 2 alternative search queries for the following question.
Think about how the code might actually be written — function names,
class names, variable names — not just how a user would phrase it.

Rules:
- Return ONLY the 2 queries, one per line
- No numbering, no bullets, no explanation, no extra text
- Each query should be meaningfully different
- Keep each query under 15 words

Original question: {question}
Alternative queries:"""

    response = requests.post(
        GROQ_API_URL,
        headers=_groq_headers(),
        json={
            "model": CHAT_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "reasoning_effort": "low",
        },
    )
    response.raise_for_status()
    raw = response.json()["choices"][0]["message"]["content"].strip()

    alternatives = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        line = re.sub(r'^[\d]+[.)]\s*', '', line)
        line = re.sub(r'^[-*•]\s*', '', line).strip()
        if len(line) < 5 or len(line) > 120:
            continue
        meta_words = ("here are", "alternative", "query", "sure", "below", "following")
        if any(m in line.lower() for m in meta_words):
            continue
        alternatives.append(line)
        if len(alternatives) == 2:
            break

    all_queries = [question] + alternatives
    print(f"  [expanded queries] {all_queries}")
    return all_queries


def multi_query_retrieve(question: str, user_id: str, top_k: int = 5) -> list[dict]:
    queries = expand_query(question)
    all_vector_results = []
    all_bm25_results   = []

    for q in queries:
        all_vector_results.extend(vector_retrieve(q, user_id, top_k=10))
        all_bm25_results.extend(bm25_retrieve(q, user_id, top_k=10))

    def dedup(chunks: list[dict]) -> list[dict]:
        seen, unique = set(), []
        for c in chunks:
            key = f"{c['file']}:{c['line_start']}"
            if key not in seen:
                seen.add(key)
                unique.append(c)
        return unique

    all_vector_results = dedup(all_vector_results)
    all_bm25_results   = dedup(all_bm25_results)

    fused = reciprocal_rank_fusion(
        all_vector_results, all_bm25_results,
        top_k=15, vector_weight=0.4, bm25_weight=0.6,
    )

    return rerank(question, fused, top_k=top_k)