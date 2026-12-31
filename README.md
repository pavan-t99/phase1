# PS1 Phase 1: AB PM-JAY plain RAG
## Files
| File | Job |
|---|---|
| config.py, common.py | settings, database, models |
| parse.py, workers/ | Docling + Unstructured + PyMuPDF fallback |
| vision.py | figure descriptions (GPU) |
| extract.py | LLM document details with quote check |
| chunking.py, build_index.py | routed chunks into PostgreSQL |
| rag.py, main.py | LangGraph flow and questions |
| evaluate.py, judge.py | retrieval scores, answers, RAGAS |
| daily_update.py | end-of-day: check, extract, update database, mail |

## Setup
1. `bash setup.sh`
2. Database: `POSTGRES_PASSWORD=yourpass docker compose up -d` (or any PostgreSQL with pgvector).
3. `cp .env.example .env`, fill it, then `source .env`.
4. Put the 19 PDFs in `data/pdfs/`. Put `golden_questions_v1.csv`, `practice_questions_v1.csv` and
   `document_metadata_final.csv` (renamed `reviewed_metadata.csv`) in `data/`.
5. Check `data/version_links.csv`; set `reviewed` to `yes` only for links you verified.

## Run
    python vision.py          # optional, GPU
    python build_index.py
    python evaluate.py --answers
    python main.py "your question"
    python daily_update.py --check-only

## Daily schedule (Linux cron, 8 pm)
    0 20 * * * cd /path/ps1 && . ./.env && python daily_update.py >> data/daily.log 2>&1

## Kaggle note
Kaggle has no Docker and deletes its database after a session. It is fine for build and evaluation. The daily job
needs a machine that stays on and a permanent PostgreSQL.

## Limitations
- The source page in data/sources.json is not verified; confirm it with your mentor.
- New documents are marked needs_review; version links are never applied automatically.
- A file replaced under the same URL is found only with `--recheck`.
- Golden questions are not expert-reviewed; the practice set is small; golden was seen before.
- Citation checks do not prove support. Research baseline, not production.
- Outside the programme document: rank_bm25, Tesseract, Qwen2.5-VL, Phi-4-mini, Gemini, Playwright.
