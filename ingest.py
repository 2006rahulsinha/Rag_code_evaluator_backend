# backend/ingest.py
import os
import tempfile
import git
import chromadb
import requests
from config import CHROMA_PATH, COLLECTION_NAME, CODE_EXTENSIONS

OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"


def get_collection():
    db = chromadb.PersistentClient(path=CHROMA_PATH)
    return db.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space" : "cosine"}
        )


def chunk_file(filepath: str, repo_root: str) -> list[dict]:
    with open(filepath, "r", errors="ignore") as f:
        source = f.read()

    lines = source.splitlines()
    chunks = []
    current_chunk_lines = []
    current_start = 0

    for i, line in enumerate(lines):
        stripped = line.strip()

        if stripped.startswith(("def ", "class ", "function ", "const ", "export function ")):
            if current_chunk_lines:
                chunks.append({
                    "content":    "\n".join(current_chunk_lines),
                    "file":       os.path.relpath(filepath, repo_root),
                    "line_start": current_start + 1,
                    "line_end":   i,
                })
            current_chunk_lines = [line]
            current_start = i
        else:
            current_chunk_lines.append(line)

    if current_chunk_lines:
        chunks.append({
            "content":    "\n".join(current_chunk_lines),
            "file":       os.path.relpath(filepath, repo_root),
            "line_start": current_start + 1,
            "line_end":   len(lines),
        })

    # keep chunks between 50 and 2000 chars — stays within Ollama's context
    return [c for c in chunks if 50 < len(c["content"]) < 2000]


def embed_single(text: str) -> list[float]:
    response = requests.post(
        f"{OLLAMA_URL}/api/embeddings",
        json={
            "model": EMBED_MODEL,
            "prompt": text,
        }
    )
    response.raise_for_status()
    return response.json()["embedding"]


def embed_chunks(chunks: list[dict]) -> list[list[float]]:
    embeddings = []
    total = len(chunks)

    for i, chunk in enumerate(chunks):
        try:
            embedding = embed_single(chunk["content"])
            embeddings.append(embedding)

        except Exception as e:
            print(f"  Error at chunk {i}: {e}")
            # insert a zero vector so indexing doesn't break
            # we'll skip this chunk gracefully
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
                       {"node_modules", ".git", "__pycache__", ".venv", "dist", "build"}]

            for fname in files:
                ext = os.path.splitext(fname)[1]
                if ext in CODE_EXTENSIONS:
                    filepath = os.path.join(root, fname)
                    chunks = chunk_file(filepath, tmpdir)
                    all_chunks.extend(chunks)

        print(f"Found {len(all_chunks)} chunks across the repo")

        # embed all chunks
        all_embeddings = embed_chunks(all_chunks)

        # filter out any chunks that failed to embed
        valid = [(c, e) for c, e in zip(all_chunks, all_embeddings) if e is not None]
        all_chunks   = [v[0] for v in valid]
        all_embeddings = [v[1] for v in valid]

        print(f"Successfully embedded {len(all_chunks)} chunks")

        # clear old data before inserting
        try:
            collection.delete(where={"file": {"$ne": ""}})
            print("Cleared old chunks from DB")
        except:
            pass

        collection.add(
            ids        = [f"chunk_{i}" for i in range(len(all_chunks))],
            embeddings = all_embeddings,
            documents  = [c["content"] for c in all_chunks],
            metadatas  = [{"file": c["file"], "line_start": c["line_start"],
                           "line_end": c["line_end"]} for c in all_chunks],
        )

        return {"chunks_indexed": len(all_chunks), "repo": github_url}