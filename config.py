# backend/config.py
import os
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY   = os.getenv("GEMINI_API_KEY")
CHAT_MODEL       = "llama3.2"          # still using Ollama for generation
CHROMA_PATH      = "./chroma_db"
COLLECTION_NAME  = "codebase"
CODE_EXTENSIONS  = {".py", ".ts", ".js", ".tsx", ".jsx"}