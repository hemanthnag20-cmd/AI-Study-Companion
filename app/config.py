import os
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:  # keeps the logic importable without python-dotenv
    pass

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
MODELS = [m.strip() for m in os.getenv("GEMINI_MODELS", "gemini-3.5-flash-lite,gemini-3.1-flash-lite").split(",") if m.strip()]
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
USE_RERANKER = os.getenv("USE_RERANKER", "1") == "1"
DATA_DIR = os.getenv("DATA_DIR", "data")
DB_PATH = os.getenv("DB_PATH", os.path.join(DATA_DIR, "study.db"))
CHROMA_PATH = os.path.join(DATA_DIR, "chroma")
UPLOAD_DIR = os.path.join(DATA_DIR, "uploads")
TOP_K = int(os.getenv("TOP_K", "5"))
# If the best dense similarity is below this, the question is treated as out of scope
# and the LLM is not even called. Calibrate it with eval/run_eval.py.
MIN_SIMILARITY = float(os.getenv("MIN_SIMILARITY", "0.15"))

SECRET_KEY = os.getenv("SECRET_KEY", "")          # optional; otherwise a key is generated into data/secret.key
TEACHER_CODE = os.getenv("TEACHER_CODE", "")      # invite code needed to register as a teacher (empty = disabled)
OCR_ENABLED = os.getenv("OCR_ENABLED", "1") == "1"
OCR_MAX_PAGES = int(os.getenv("OCR_MAX_PAGES", "40"))
