"""Database, models and small helpers. Models load only when first used."""
import functools, hashlib, json, re
import numpy as np
import config

def sha256(path): return hashlib.sha256(open(path, "rb").read()).hexdigest()
def words(t): return re.findall(r"[\u0900-\u097F]+|[a-z0-9]+", t.lower())
def get_json(raw):
    try: return json.loads(re.search(r"\{.*\}", raw, re.S).group())
    except Exception: return None

SCHEMA = f"""
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS documents(doc_id text PRIMARY KEY, file_hash text UNIQUE, file_name text,
  source_url text, title text, doc_type text, authority text, publication_date text,
  date_available text, date_updated timestamptz DEFAULT now(), pages int, needs_review boolean DEFAULT true);
CREATE TABLE IF NOT EXISTS chunks(variant text, id text, doc_id text REFERENCES documents ON DELETE CASCADE,
  pages int[], kind text, title text, parent text, search text, embedding vector({config.EMBED_DIM}),
  tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', search)) STORED, PRIMARY KEY(variant, id));
CREATE INDEX IF NOT EXISTS chunks_tsv ON chunks USING gin(tsv);
CREATE INDEX IF NOT EXISTS chunks_vec ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE TABLE IF NOT EXISTS update_log(run_at timestamptz DEFAULT now(), file_name text, is_appended boolean,
  any_errors boolean, error_details text);
"""
def connect():
    import psycopg
    from pgvector.psycopg import register_vector
    assert config.DATABASE_URL, "Set DATABASE_URL (see .env.example)"
    db = psycopg.connect(config.DATABASE_URL, autocommit=True)
    db.execute(SCHEMA); register_vector(db)
    db.execute("SET hnsw.ef_search = 200")
    return db

@functools.lru_cache(None)
def embedder():
    import torch
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(config.EMBED)
    if torch.cuda.is_available(): m.half()
    return m
def embed(texts):
    return embedder().encode(list(texts), batch_size=16, normalize_embeddings=True).astype(np.float32)

@functools.lru_cache(None)
def _local():
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    return (AutoTokenizer.from_pretrained(config.LOCAL_LLM),
            AutoModelForCausalLM.from_pretrained(config.LOCAL_LLM, torch_dtype=torch.float16, device_map="auto"))

def generate(system, user, max_new=500):
    """returns text, input tokens, output tokens. Same shape for both providers."""
    if config.LLM_PROVIDER == "gemini":
        import os, time
        from google import genai
        from google.genai import types
        r = genai.Client(api_key=os.environ["GEMINI_API_KEY"]).models.generate_content(
            model=config.GEMINI_MODEL, contents=user,
            config=types.GenerateContentConfig(system_instruction=system, temperature=0))
        time.sleep(13)   # free tier rate limit
        u = r.usage_metadata
        return r.text or "", u.prompt_token_count or 0, u.candidates_token_count or 0
    import torch
    tok, llm = _local()
    x = tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": user}],
            add_generation_prompt=True, return_tensors="pt", return_dict=True).to(llm.device)
    n = x["input_ids"].shape[1]
    with torch.inference_mode(): y = llm.generate(**x, max_new_tokens=max_new, do_sample=False)
    return tok.decode(y[0][n:], skip_special_tokens=True), n, y.shape[1] - n
