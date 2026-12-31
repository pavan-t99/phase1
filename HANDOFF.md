# PS1 handoff (30 December 2026). Paste or upload this in a new chat

## How to help me
Plain simple English, short replies. Explain what and why before code. Full copy-paste code. Don't guess; say what is
untested. Say before using any technology outside the programme document. Sum up from my output at the end of a day.

## Project
AB PM-JAY "Eligibility, Entitlements and Rights Reasoning". Kaggle, 2x T4. Phases: P1 plain RAG; P2 deterministic
policy layer; P3 adaptive control; P4 real-data grounding. Follow "AB-PMJAY Programme Introduction (22 Aug 2026)".
Mentor brief: https://claude.ai/artifact/2GrQMmFysC29uLim8ZoLAU

## Data
19 PDFs (465 pages), IDs DOC001-DOC019, Kaggle dataset phase1pr. Dataset portal holds questions, metadata,
image_text.json. golden_questions_v1.csv: 36 (AI-drafted, approved by me, no expert review).
practice_questions_v1.csv: 21. document_metadata_final.csv: hand-checked details.

## Old Phase 1 system (the only one with results)
PyMuPDF + Tesseract, Qwen2.5-VL figures, routed chunking (1791), bge-m3 + BM25 + RRF, PostgreSQL/pgvector,
Qwen2.5-7B. Golden: Recall@5 0.969, NDCG@5 0.865, 27 correct / 6 partial / 3 wrong (AI graded), correct page 26/27,
abstention 9/9. Fixed chunking: 0.784, 0.735, 25/4/7. Wrong: Q21, Q25, Q26.

## Parser test (10 pages, 50 facts, AI scored)
Facts: PyMuPDF 76%, Docling 78%, MinerU 58% (failed Hindi), Unstructured 88%.
Tables as real tables: 0%, 100%, 100%, 86%. Figure step was not in the test.
Decision: use Docling (main) + Unstructured (hard pages), PyMuPDF fallback. Tesseract is still inside both.

## Code delivered, NOT yet run on Kaggle
1. complete_ps1-phase1-routed-rag.ipynb: full pipeline notebook (tested with stand-ins only).
2. ps1_project.zip: the same as separate files, plus daily_update.py. Tested with a local web page, a real
   PostgreSQL + pgvector and stand-in models. Real parsers, models, reranker, mail and Langfuse are untested.
   Difference: in the project, version links in data/version_links.csv are OFF until marked reviewed=yes.

## Mentor's roadmap (replaces manual extraction)
One end-of-day script: (I) check source URL/section for new PDFs, keep AVAILABLE_PDFS and NEW_PDFS, download,
mail trigger; (II) LLM reads new PDFs and writes a CSV; (III) append to database from that CSV with date of update,
date the PDF was available, number of files updated, is_appended, any_errors, error_details.

## Version links found (confirm in the documents)
DOC017 (30 May 2025) supersedes DOC018 for SOS time (5 hours). DOC016 (12 Aug 2024) changes Annexure 1 of the Dec
2021 guidelines (DOC008). DOC003 amends BIS guideline sections 1E, 8B. DOC005 and DOC014 (effective 17 April 2026)
supersede earlier documents on their subjects. DOC015 (21 July 2026) supersedes conflicting claims instructions.

## Next
1. Ask mentor for the exact source page URL(s); set data/sources.json. The default URL is unverified.
2. Run setup.sh, build_index.py, evaluate.py --answers on Kaggle; paste errors.
3. Test daily_update.py --check-only, then mail, then a full run with a permanent database.
4. Human-grade answers; verify version links; write the report; get expert review.
5. Gemini comparison, Langfuse keys, GitHub upload. Then freeze Phase 1 and start Phase 2 with a test set
   written by someone else.

## Limitations
No expert-reviewed answers; small practice set; golden already seen; parser test is small; citation checks do not
prove support; small local judge; most effective dates unknown; Langfuse cloud not self-hosted; a replaced file under
the same URL needs --recheck. Research baseline, not production.
