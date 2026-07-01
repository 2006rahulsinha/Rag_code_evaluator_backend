# backend/main.py
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from ingest import ingest_repo
from query import query_codebase, query_codebase_stream,query_with_memory, query_with_memory_stream
from visualize import get_embedding_space
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5000","http://localhost:5173"],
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
def ingest(req: IngestRequest):
    try:
        return ingest_repo(req.github_url)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query")
def query(req: QueryRequest):
    try:
        return query_codebase(req.question)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query/stream")
def query_stream(req: QueryRequest):
    try:
        return StreamingResponse(
            query_codebase_stream(req.question),
            media_type="text/event-stream",    
            headers={
                "Cache-Control": "no-cache",   
                "X-Accel-Buffering": "no",     
            }
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
@app.post("/query/memory")
def query_memory(req: MemoryQueryRequest):
    try:
        return query_with_memory(req.question, req.history)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query/memory/stream")
def query_memory_stream(req: MemoryQueryRequest):
    try:
        return StreamingResponse(
            query_with_memory_stream(req.question, req.history),
            media_type="text/event-stream",
            headers={
                "Cache-Control":    "no-cache",
                "X-Accel-Buffering": "no",
            }
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
@app.get("/embedding-space")
def embedding_space(method: str = "umap"):
    try:
        return get_embedding_space(method=method)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
@app.get("/status")
def status():
    return {"status": "ok"}