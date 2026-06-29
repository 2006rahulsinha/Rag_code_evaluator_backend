# backend/ingest.py
import os
import tempfile
import git
import chromadb
import requests
import time
from config import CHROMA_PATH, COLLECTION_NAME, CODE_EXTENSIONS


OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"   # 8192-token context, asymmetric prefix support


def get_collection():
    db = chromadb.PersistentClient(path=CHROMA_PATH)
    return db.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )


def chunk_file(filepath: str, repo_root: str) -> list[dict]:
    with open(filepath, "r", errors="ignore") as f:
        source = f.read()

    lines       = source.splitlines()
    total_lines = len(lines)
    chunks      = []
    rel_path    = os.path.relpath(filepath, repo_root)

    # CHILD window: tight 50-line chunks with 10-line overlap.
    # Small child = discriminative embedding = high retrieval accuracy.
    # We store a separate PARENT window (120 lines) alongside each child
    # so the LLM gets full context without hurting vector search quality.
    child_window  = 50    # lines embedded and searched against
    parent_window = 120   # lines stored for LLM context
    overlap       = 10
    step          = child_window - overlap

    if total_lines <= child_window:
        raw_child = source.strip()
        if len(raw_child) > 100:
            # parent = whole file (it's small)
            raw_parent = raw_child
            embed_text = f"# File: {rel_path}\n{raw_child}"
            chunks.append({
                "embed_content": embed_text,    # what gets vectorised
                "child_content": raw_child,     # what reranker scores on
                "parent_content": raw_parent,   # what LLM sees
                "file":        rel_path,
                "line_start":  1,
                "line_end":    total_lines,
            })
        return chunks

    for start in range(0, total_lines, step):
        child_end   = min(start + child_window, total_lines)
        raw_child   = "\n".join(lines[start:child_end]).strip()

        if len(raw_child) < 150:
            continue

        # parent window: 120 lines centred on the child chunk
        center      = (start + child_end) // 2
        p_start     = max(0, center - parent_window // 2)
        p_end       = min(total_lines, p_start + parent_window)
        p_start     = max(0, p_end - parent_window)   # re-anchor if near EOF
        raw_parent  = "\n".join(lines[p_start:p_end]).strip()

        # metadata header baked into embed text only — not stored in DB
        embed_text  = f"# File: {rel_path}\n{raw_child}"

        chunks.append({
            "embed_content":  embed_text,    # vectorised (child + filename header)
            "child_content":  raw_child,     # reranker input (tight, focused)
            "parent_content": raw_parent,    # LLM input (full context)
            "file":           rel_path,
            "line_start":     start + 1,
            "line_end":       child_end,
            "parent_start":   p_start + 1,
            "parent_end":     p_end,
        })

        if child_end == total_lines:
            break

    return chunks


def merge_small_chunks(chunks: list[dict], min_chars: int = 300) -> list[dict]:
    # Merge consecutive tiny child chunks from the same file.
    # Threshold is lower (300 chars) since child chunks are now 50 lines —
    # only truly tiny files (config, __init__) will trigger this.
    if not chunks:
        return chunks

    merged = []
    i = 0

    while i < len(chunks):
        current = chunks[i]

        while (
            i + 1 < len(chunks)
            and len(current["child_content"]) < min_chars
            and chunks[i + 1]["file"] == current["file"]
        ):
            nxt        = chunks[i + 1]
            new_child  = current["child_content"] + "\n\n" + nxt["child_content"]
            new_parent = current["parent_content"] + "\n\n" + nxt["parent_content"]
            new_embed  = f"# File: {current['file']}\n{new_child}"
            current = {
                "embed_content":  new_embed,
                "child_content":  new_child,
                "parent_content": new_parent,
                "file":           current["file"],
                "line_start":     current["line_start"],
                "line_end":       nxt["line_end"],
                "parent_start":   current.get("parent_start", current["line_start"]),
                "parent_end":     nxt.get("parent_end", nxt["line_end"]),
            }
            i += 1

        # safety cap: never embed more than 3500 chars
        if len(current["child_content"]) < 4000:
            merged.append(current)

        i += 1

    return merged


def embed_single(text: str) -> list[float]:
    # nomic-embed-text asymmetric prefix for document passages.
    # Truncate to 3500 chars as a safety net against Ollama context limits.
    prompt = f"search_document: {text[:3500]}"
    response = requests.post(
        f"{OLLAMA_URL}/api/embeddings",
        json={"model": EMBED_MODEL, "prompt": prompt}
    )
    response.raise_for_status()
    return response.json()["embedding"]


def embed_chunks(chunks: list[dict]) -> list[list[float]]:
    embeddings = []
    total = len(chunks)

    for i, chunk in enumerate(chunks):
        try:
            embedding = embed_single(chunk["embed_content"])
            embeddings.append(embedding)
        except Exception as e:
            print(f"  Error at chunk {i} (size={len(chunk['embed_content'])} chars): {e}")
            time.sleep(2)
            embeddings.append(None)

        if (i + 1) % 50 == 0:
            print(f"  Embedded {i+1}/{total} chunks...")

    return embeddings


def ingest_repo(github_url: str) -> dict:
    collection = get_collection()

    with tempfile.TemporaryDirectory() as tmpdir:
        print(f"Cloning {github_url}...")
        git.Repo.clone_from(github_url, tmpdir)

        all_chunks = []
        for root, dirs, files in os.walk(tmpdir):
            dirs[:] = [d for d in dirs if d not in
                       {"node_modules", ".git", "__pycache__", ".venv", "dist", "build",
                        "examples", "docs", "doc", "demo", "demos", "samples"}]

            for fname in files:
                ext = os.path.splitext(fname)[1]
                if ext in CODE_EXTENSIONS:
                    filepath = os.path.join(root, fname)
                    chunks   = chunk_file(filepath, tmpdir)
                    all_chunks.extend(chunks)

        print(f"Found {len(all_chunks)} chunks across the repo")

        all_chunks = merge_small_chunks(all_chunks)
        print(f"After merging small chunks: {len(all_chunks)} chunks")

        all_embeddings = embed_chunks(all_chunks)

        valid          = [(c, e) for c, e in zip(all_chunks, all_embeddings) if e is not None]
        all_chunks     = [v[0] for v in valid]
        all_embeddings = [v[1] for v in valid]

        print(f"Successfully embedded {len(all_chunks)} chunks")

        try:
            collection.delete(where={"file": {"$ne": ""}})
            print("Cleared old chunks from DB")
        except Exception:
            pass

        # Store child_content as the searchable document (tight, focused).
        # Store parent_content in metadata so query.py can retrieve it for the LLM.
        # The embed vector was computed from embed_content (child + filename header).
        collection.add(
            ids        = [f"chunk_{i}" for i in range(len(all_chunks))],
            embeddings = all_embeddings,
            documents  = [c["child_content"] for c in all_chunks],
            metadatas  = [
                {
                    "file":           c["file"],
                    "line_start":     c["line_start"],
                    "line_end":       c["line_end"],
                    "parent_content": c["parent_content"],
                    "parent_start":   c.get("parent_start", c["line_start"]),
                    "parent_end":     c.get("parent_end",   c["line_end"]),
                }
                for c in all_chunks
            ],
        )

        return {"chunks_indexed": len(all_chunks), "repo": github_url}