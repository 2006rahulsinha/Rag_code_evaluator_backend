# backend/query.py
import chromadb
import requests
import json
import os
from typing import Generator
from rank_bm25 import BM25Okapi
from config import CHAT_MODEL, CHROMA_PATH, COLLECTION_NAME
from sentence_transformers import CrossEncoder
import re
from scipy.special import expit
OLLAMA_URL  = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"
reranker    = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
_bm25_cache = None
TEST_FILE_PATTERNS = ("test_", "tests\\", "tests/", "/test/", "\\test\\", "_test.py")

def _is_test_file(filepath: str) -> bool:
    return any(p in filepath for p in TEST_FILE_PATTERNS)


def get_collection():
    db = chromadb.PersistentClient(path=CHROMA_PATH)
    return db.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )


def rerank(question: str, chunks: list[dict], top_k: int = 5, threshold: float = 0.3) -> list[dict]:
    if not chunks:
        return chunks

    # hard-filter test files unless the question is explicitly about tests
    question_lower     = question.lower()
    asking_about_tests = any(
        w in question_lower for w in ("test", "pytest", "unittest", "fixture", "mock")
    )
    if not asking_about_tests:
        non_test = [c for c in chunks if not _is_test_file(c["file"])]
        if non_test:
            chunks = non_test

    # reranker scores on child_content — tight, focused, high signal
    pairs      = [(question, chunk["child_content"]) for chunk in chunks]
    raw_scores = reranker.predict(pairs)          # raw logits, NOT 0-1
    scores     = expit(raw_scores)                 # calibrate to 0-1 probability

    for chunk, raw, score in zip(chunks, raw_scores, scores):
        chunk["rerank_score_raw"] = round(float(raw), 4)   # keep for debugging
        chunk["rerank_score"]     = round(float(score), 4) # calibrated, use this

    reranked = sorted(chunks, key=lambda x: x["rerank_score"], reverse=True)
    filtered = [c for c in reranked if c["rerank_score"] > threshold]
    return filtered[:top_k] if filtered else reranked[:1]
def analyze_rerank_thresholds(eval_samples: list[dict]):
    """
    eval_samples: [{"question": str, "chunks": list[dict], "relevant_files": set[str]}]
    Prints score distribution for relevant vs irrelevant chunks so you can pick
    a real threshold instead of assuming 0.5.
    """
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

    # sweep thresholds, report precision/recall at each
    for t in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
        tp = sum(1 for s in relevant_scores if s > t)
        fp = sum(1 for s in irrelevant_scores if s > t)
        fn = sum(1 for s in relevant_scores if s <= t)
        precision = tp / (tp + fp) if (tp + fp) else 0
        recall    = tp / (tp + fn) if (tp + fn) else 0
        print(f"threshold={t:.1f}  precision={precision:.3f}  recall={recall:.3f}")

def embed_query(question: str) -> list[float]:
    # asymmetric counterpart to "search_document:" used at ingest time
    prefixed = f"search_query: {question}"
    response = requests.post(
        f"{OLLAMA_URL}/api/embeddings",
        json={"model": EMBED_MODEL, "prompt": prefixed}
    )
    response.raise_for_status()
    return response.json()["embedding"]


def vector_retrieve(question: str, top_k: int = 12) -> list[dict]:
    collection   = get_collection()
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
            "child_content":  doc,                        # tight chunk — for reranker
            "parent_content": meta.get("parent_content", doc),  # wide chunk — for LLM
            "file":           meta["file"],
            "line_start":     meta["line_start"],
            "line_end":       meta["line_end"],
            "parent_start":   meta.get("parent_start", meta["line_start"]),
            "parent_end":     meta.get("parent_end",   meta["line_end"]),
            "score":          round(1 - dist, 3),
        })

    return chunks


def tokenize(text: str) -> list[str]:
    # Preserves compound terms AND splits them so BM25 matches both
    # "embed_query" as a unit and "embed"/"query" individually.
    tokens = []
    for word in re.findall(r"[a-zA-Z_][a-zA-Z0-9_]*", text):
        tokens.append(word.lower())

        # snake_case split: embed_query → [embed, query]
        parts = [p for p in word.split("_") if p]
        if len(parts) > 1:
            tokens.extend(p.lower() for p in parts)

        # camelCase split: embedQuery → [embed, query]
        camel_parts = re.findall(r'[A-Z]?[a-z]+|[A-Z]+(?=[A-Z]|$)', word)
        if len(camel_parts) > 1:
            tokens.extend(p.lower() for p in camel_parts)

    return tokens

def _get_bm25_index():
    global _bm25_cache
    collection = get_collection()
    current_count = collection.count()

    if _bm25_cache is not None and _bm25_cache[3] == current_count:
        return _bm25_cache[0], _bm25_cache[1], _bm25_cache[2]

    all_data  = collection.get(include=["documents", "metadatas"])
    documents = all_data["documents"]
    metadatas = all_data["metadatas"]
    tokenized = [tokenize(doc) for doc in documents]
    bm25      = BM25Okapi(tokenized)

    _bm25_cache = (bm25, documents, metadatas, current_count)
    print(f"  [bm25] rebuilt index ({current_count} docs)")
    return bm25, documents, metadatas

def bm25_retrieve(question: str, top_k: int = 12) -> list[dict]:
    bm25, documents, metadatas = _get_bm25_index()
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
        f"{OLLAMA_URL}/api/chat",
        json={
            "model":    CHAT_MODEL,
            "messages": [{"role": "user", "content": contextualize_prompt}],
            "stream":   False,
        }
    )
    response.raise_for_status()
    rewritten = response.json()["message"]["content"].strip()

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

    # LLM gets parent_content — the wider 120-line window for full context.
    # Reranker already ran on the tight child_content, so parent swap is safe here.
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

    # only user turns from history — prior assistant answers compound hallucinations
    history_user_only = [m for m in history[-6:] if m["role"] == "user"]
    messages.extend(history_user_only)

    messages.append({
        "role":    "user",
        "content": f"Here is relevant code from the codebase:\n\n{context}\n\nQuestion: {question}",
    })

    return messages


def retrieve(question: str, top_k: int = 3) -> list[dict]:
    return multi_query_retrieve(question, top_k=top_k)


def build_prompt(question: str, chunks: list[dict]) -> str:
    # LLM gets parent_content for full context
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


def query_codebase(question: str) -> dict:
    chunks = retrieve(question, top_k=5)
    prompt = build_prompt(question, chunks)

    response = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model":    CHAT_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "stream":   False,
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
            "model":    CHAT_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "stream":   True,
        },
        stream=True,
    ) as response:
        response.raise_for_status()

        for line in response.iter_lines():
            if not line:
                continue
            data  = json.loads(line)
            token = data.get("message", {}).get("content", "")

            if token:
                yield f"data: {json.dumps({'type': 'token', 'token': token})}\n\n"

            if data.get("done"):
                yield f"data: {json.dumps({'type': 'done'})}\n\n"
                break


def query_with_memory(question: str, history: list[dict]) -> dict:
    standalone_question = contextualize_query(question, history)
    chunks              = retrieve(standalone_question, top_k=5)
    messages            = build_prompt_with_history(question, chunks, history)

    response = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model":    CHAT_MODEL,
            "messages": messages,
            "stream":   False,
        }
    )
    response.raise_for_status()

    return {
        "answer":               response.json()["message"]["content"],
        "sources":              chunks,
        "contextualized_query": standalone_question,
    }


def query_with_memory_stream(question: str, history: list[dict]) -> Generator:
    standalone_question = contextualize_query(question, history)
    chunks              = retrieve(standalone_question, top_k=5)

    yield f"data: {json.dumps({'type': 'sources', 'sources': chunks, 'contextualized_query': standalone_question})}\n\n"

    messages = build_prompt_with_history(question, chunks, history)

    with requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model":    CHAT_MODEL,
            "messages": messages,
            "stream":   True,
        },
        stream=True,
    ) as response:
        response.raise_for_status()

        for line in response.iter_lines():
            if not line:
                continue
            data  = json.loads(line)
            token = data.get("message", {}).get("content", "")

            if token:
                yield f"data: {json.dumps({'type': 'token', 'token': token})}\n\n"

            if data.get("done"):
                yield f"data: {json.dumps({'type': 'done'})}\n\n"
                break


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
        f"{OLLAMA_URL}/api/chat",
        json={
            "model":    CHAT_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "stream":   False,
        }
    )
    response.raise_for_status()

    raw = response.json()["message"]["content"].strip()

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


def multi_query_retrieve(question: str, top_k: int = 5) -> list[dict]:
    queries = expand_query(question)
    all_vector_results = []
    all_bm25_results   = []

    for q in queries:
        all_vector_results.extend(vector_retrieve(q, top_k=10))
        all_bm25_results.extend(bm25_retrieve(q, top_k=10))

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
        all_vector_results,
        all_bm25_results,
        top_k=15,
        vector_weight=0.4,
        bm25_weight=0.6,
    )

    return rerank(question, fused, top_k=top_k)