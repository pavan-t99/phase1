"""All settings. Secrets come from environment variables, never from code."""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parent
DATA = Path(os.getenv("PS1_DATA", ROOT / "data"))
PDF_DIR, WORK, OUT = DATA / "pdfs", DATA / "work", DATA / "outputs"
for d in (PDF_DIR, WORK, OUT): d.mkdir(parents=True, exist_ok=True)

DATABASE_URL = os.getenv("DATABASE_URL", "")          # postgresql://user:password@host:5432/ps1
EMBED = "BAAI/bge-m3"
RERANKER = "BAAI/bge-reranker-v2-m3"
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "local")     # local (GPU) or gemini (no GPU)
LOCAL_LLM = "Qwen/Qwen2.5-7B-Instruct"
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
VLM = "Qwen/Qwen2.5-VL-7B-Instruct"
DOCLING_PYTHON = os.getenv("DOCLING_PYTHON", "python")
UNSTRUCTURED_PYTHON = os.getenv("UNSTRUCTURED_PYTHON", "python")
TOP_K, TOP_EACH, RRF_K, TIE = 5, 20, 60, 0.02
EMBED_DIM = 1024
