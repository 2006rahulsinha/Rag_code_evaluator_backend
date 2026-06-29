# backend/config.py
import os
from dotenv import load_dotenv

load_dotenv()
CHAT_MODEL = "codellama"           # still using Ollama for generation
CHROMA_PATH      = "./chroma_db"
COLLECTION_NAME  = "codebase"
CODE_EXTENSIONS  = {".py", ".ts", ".js", ".tsx", ".jsx"}
