# backend/main.py
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from ingest import ingest_repo
from query import query_codebase, query_codebase_stream

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class IngestRequest(BaseModel):
    github_url: str

class QueryRequest(BaseModel):
    question: str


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


@app.get("/status")
def status():
    return {"status": "ok"}