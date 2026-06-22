# backend/config.py
import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY   = os.getenv("OPENAI_API_KEY")
EMBED_MODEL      = "text-embedding-3-small"   # cheap, fast, good enough
CHAT_MODEL       = "gpt-4o-mini"              # for generating answers
CHROMA_PATH      = "./chroma_db"              # where vectors are saved to disk
COLLECTION_NAME  = "codebase"
CHUNK_OVERLAP    = 50                         # lines shared between chunks
CODE_EXTENSIONS  = {".py", ".ts", ".js", ".tsx", ".jsx"}