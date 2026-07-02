# backend/ingest.py
import socket
_orig_getaddrinfo = socket.getaddrinfo
def _getaddrinfo_ipv4(*args, **kwargs):
    return [r for r in _orig_getaddrinfo(*args, **kwargs) if r[0] == socket.AF_INET]
socket.getaddrinfo = _getaddrinfo_ipv4

from fastapi import FastAPI, HTTPException, Depends
import os
import tempfile
import git
import time
import nomic
from nomic import embed
from config import CODE_EXTENSIONS

NOMIC_MODEL = "nomic-embed-text-v1.5"
NOMIC_DIMENSIONALITY = 768  # matches Supabase column: vector(768)
BATCH_SIZE = 50  # chunks per API call — balances speed vs payload size

_nomic_login_done = False


def _ensure_nomic_login():
    global _nomic_login_done
    if not _nomic_login_done:
        nomic.login(os.environ["NOMIC_API_KEY"])
        _nomic_login_done = True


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


def embed_chunks(chunks: list[dict]) -> list[list[float] | None]:
    _ensure_nomic_login()

    total = len(chunks)
    embeddings: list[list[float] | None] = [None] * total

    for batch_start in range(0, total, BATCH_SIZE):
        batch_end = min(batch_start + BATCH_SIZE, total)
        batch     = chunks[batch_start:batch_end]
        texts     = [c["embed_content"][:3500] for c in batch]

        max_attempts = 3
        for attempt in range(1, max_attempts + 1):
            try:
                output = embed.text(
                    texts=texts,
                    model=NOMIC_MODEL,
                    task_type="search_document",
                    dimensionality=NOMIC_DIMENSIONALITY,
                )
                batch_embeddings = output["embeddings"]
                for offset, emb in enumerate(batch_embeddings):
                    embeddings[batch_start + offset] = emb
                break  # success, stop retrying this batch
            except Exception as e:
                print(f"  Error embedding batch {batch_start}-{batch_end} (attempt {attempt}/{max_attempts}): {e}")
                if attempt < max_attempts:
                    time.sleep(2 * attempt)  # exponential-ish backoff: 2s, 4s
                else:
                    print(f"  Giving up on batch {batch_start}-{batch_end} after {max_attempts} attempts")

        print(f"  Embedded {batch_end}/{total} chunks...")

    return embeddings


def ingest_repo(github_url: str, user_id: str) -> dict:
    from db import supabase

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

        # single-active-repo-per-user: wipe ALL this user's old chunks first
        supabase.table("code_chunks").delete().eq("user_id", user_id).execute()
        print("Cleared old chunks for this user")

        rows = [
            {
                "user_id":        user_id,
                "repo":           github_url,
                "file":           c["file"],
                "line_start":     c["line_start"],
                "line_end":       c["line_end"],
                "parent_start":   c.get("parent_start", c["line_start"]),
                "parent_end":     c.get("parent_end",   c["line_end"]),
                "child_content":  c["child_content"],
                "parent_content": c["parent_content"],
                "embedding":      embedding,
            }
            for c, embedding in zip(all_chunks, all_embeddings)
        ]

        # batch insert — Supabase recommends chunks of ~500 rows per call
        for i in range(0, len(rows), 500):
            supabase.table("code_chunks").insert(rows[i:i + 500]).execute()

        return {"chunks_indexed": len(all_chunks), "repo": github_url}