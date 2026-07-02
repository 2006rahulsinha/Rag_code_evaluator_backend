# backend/main.py
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from ingest import ingest_repo
from query import query_codebase, query_codebase_stream,query_with_memory, query_with_memory_stream
from visualize import get_embedding_space
from auth import get_current_user
from fastapi import Depends
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5000","http://localhost:5173","https://rag-code-evaluator-frontend.vercel.app/"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class IngestRequest(BaseModel):
    github_url: str

class QueryRequest(BaseModel):
    question: str

class MemoryQueryRequest(BaseModel):
    question: str
    history:  list[dict] = []   # defaults to empty — first message works fine

@app.post("/ingest")
def ingest(req: IngestRequest, user_id: str = Depends(get_current_user)):
    try:
        return ingest_repo(req.github_url, user_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/query")
def query(req: QueryRequest, user_id: str = Depends(get_current_user)):
    try:
        return query_codebase(req.question, user_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/query/stream")
def query_stream(req: QueryRequest, user_id: str = Depends(get_current_user)):
    try:
        return StreamingResponse(
            query_codebase_stream(req.question, user_id),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/query/memory")
def query_memory(req: MemoryQueryRequest, user_id: str = Depends(get_current_user)):
    try:
        return query_with_memory(req.question, req.history, user_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/query/memory/stream")
def query_memory_stream(req: MemoryQueryRequest, user_id: str = Depends(get_current_user)):
    try:
        return StreamingResponse(
            query_with_memory_stream(req.question, req.history, user_id),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/embedding-space")
def embedding_space(method: str = "umap", user_id: str = Depends(get_current_user)):
    try:
        return get_embedding_space(user_id, method=method)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    

@app.get("/my-repo")
def my_repo(user_id: str = Depends(get_current_user)):
    from db import supabase
    try:
        result = (
            supabase.table("code_chunks")
            .select("repo", count="exact")
            .eq("user_id", user_id)
            .limit(1)
            .execute()
        )
        if result.data:
            return {"repo": result.data[0]["repo"], "chunk_count": result.count}
        return {"repo": None, "chunk_count": 0}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
@app.get("/status")
def status():
    return {"status": "ok"}