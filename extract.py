"""LLM extraction of document details. A value is kept only if its quote is really in the text."""
import re
from common import generate, get_json

FIELDS = {"title": "Document title", "doc_type": "Document type",
          "authority": "Issuing authority", "publication_date": "Publication date"}

def flat(t): return re.sub(r"[^a-z0-9\u0900-\u097F]", "", str(t).lower())

def extract_metadata(first_pages):
    text = first_pages[:5000]
    raw = generate("Extract document details. Use only the text. Return only JSON with keys "
                   + ", ".join(FIELDS) + '. Each value is {"value": "...", "quote": "exact words from the text"}. '
                   "Use Unknown if not stated.", text)[0]
    j, out = get_json(raw) or {}, {}
    for k in FIELDS:
        v = j.get(k) if isinstance(j.get(k), dict) else {}
        ok = v.get("quote") and flat(v["quote"]) in flat(text)
        out[k] = str(v.get("value", "Unknown")) if ok else "Unknown"
    return out
