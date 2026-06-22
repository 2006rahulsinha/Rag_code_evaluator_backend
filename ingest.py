# backend/ingest.py
import os
import tempfile
import git
import chromadb
from openai import OpenAI
from config import OPENAI_API_KEY, EMBED_MODEL, CHROMA_PATH, COLLECTION_NAME, CODE_EXTENSIONS

client = OpenAI(api_key=OPENAI_API_KEY)

def get_collection():
    db = chromadb.PersistentClient(path=CHROMA_PATH)
    return db.get_or_create_collection(name=COLLECTION_NAME)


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
                    "content":  "\n".join(current_chunk_lines),
                    "file":     os.path.relpath(filepath, repo_root),
                    "line_start": current_start + 1,
                    "line_end":   i,
                })
            current_chunk_lines = [line]
            current_start = i
        else:
            current_chunk_lines.append(line)
    if current_chunk_lines:
        chunks.append({
            "content":  "\n".join(current_chunk_lines),
            "file":     os.path.relpath(filepath, repo_root),
            "line_start": current_start + 1,
            "line_end":   len(lines),
        })

    return [c for c in chunks if len(c["content"].strip()) > 50]


def embed_chunks(chunks: list[dict]) -> list[list[float]]:
    texts = [c["content"] for c in chunks]

    response = client.embeddings.create(
        model=EMBED_MODEL,
        input=texts,
    )
    return [item.embedding for item in response.data]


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

        all_embeddings = []
        batch_size = 100
        for i in range(0, len(all_chunks), batch_size):
            batch = all_chunks[i:i + batch_size]
            embeddings = embed_chunks(batch)
            all_embeddings.extend(embeddings)
            print(f"Embedded {min(i + batch_size, len(all_chunks))}/{len(all_chunks)}")


        collection.add(
            ids        = [f"chunk_{i}" for i in range(len(all_chunks))],
            embeddings = all_embeddings,
            documents  = [c["content"] for c in all_chunks],
            metadatas  = [{"file": c["file"], "line_start": c["line_start"],
                           "line_end": c["line_end"]} for c in all_chunks],
        )

        return {"chunks_indexed": len(all_chunks), "repo": github_url}