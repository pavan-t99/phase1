"""First-time load of all PDFs in data/pdfs.  Run: python build_index.py"""
import csv, json
from pathlib import Path
import config, parse, extract
from chunking import make_chunks
from common import connect, embed, sha256

VARIANTS = {"baseline": dict(), "fixed": dict(routed=False, figures=True), "routed": dict(figures=True)}

def reviewed_registry():
    """your hand-checked CSV (data/reviewed_metadata.csv), keyed by file hash"""
    f = config.DATA / "reviewed_metadata.csv"
    if not f.exists(): return {}
    return {r["file_hash"].strip().lower(): r for r in csv.DictReader(open(f, encoding="utf-8-sig"))}

def next_id(db, taken=()):
    used = [int(r[0][3:]) for r in db.execute("SELECT doc_id FROM documents")] + [int(t[3:]) for t in taken]
    return f"DOC{max(used, default=0) + 1:03d}"

def figure_text(h):
    f = config.DATA / "image_text_by_hash.json"
    all_ = json.loads(f.read_text()) if f.exists() else {}
    return {k.split("|")[1]: v for k, v in all_.items() if k.startswith(h)}

def add_document(db, path, doc_id, url="", date_available="", variants=VARIANTS):
    """parse, describe, chunk and store one PDF in a single transaction"""
    h = sha256(path); res = parse.parse_document(path)
    hand = reviewed_registry().get(h, {})
    meta = extract.extract_metadata("\n".join(p["body"] for p in res["pages"][:2]))
    for key, col in (("title", "Document_title"), ("doc_type", "Document_type"),
                     ("authority", "Issuing_authority"), ("publication_date", "Publication_date")):
        if hand.get(col) and not hand[col].startswith("Unknown"): meta[key] = hand[col]
    if meta["title"] == "Unknown": meta["title"] = Path(path).stem
    with db.transaction():
        db.execute("INSERT INTO documents(doc_id,file_hash,file_name,source_url,title,doc_type,authority,"
                   "publication_date,date_available,pages,needs_review) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                   (doc_id, h, Path(path).name, url, meta["title"], meta["doc_type"], meta["authority"],
                    meta["publication_date"], date_available, len(res["pages"]), not hand))
        for variant, options in variants.items():
            if variant == "baseline":
                pages = [dict(page=int(n), body=t, tables=[]) for n, t in sorted(res["baseline"].items(), key=lambda x: int(x[0]))]
            else: pages = res["pages"]
            docs = {doc_id: dict(title=meta["title"], doc_type=meta["doc_type"], pages=pages, figures=figure_text(h))}
            chunks = make_chunks(docs, **options)
            if not chunks: raise ValueError("no text found in this file")
            vectors = embed(c["search"] for c in chunks)
            with db.cursor() as cur:
                cur.executemany("INSERT INTO chunks(variant,id,doc_id,pages,kind,title,parent,search,embedding) "
                                "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                    [(variant, f"{doc_id}_{i:05d}", doc_id, c["pages"], c["kind"], c["title"], c["parent"],
                      c["search"], v) for i, (c, v) in enumerate(zip(chunks, vectors))])
    return meta

def main():
    db = connect(); hand = reviewed_registry()
    have = {r[0] for r in db.execute("SELECT file_hash FROM documents")}
    frozen = [r["Document_id"] for r in hand.values()]
    for path in sorted(config.PDF_DIR.glob("*.pdf")):
        h = sha256(path)
        if h in have: continue
        doc_id = hand[h]["Document_id"] if h in hand else next_id(db, frozen)
        try: add_document(db, path, doc_id); have.add(h); print("added", doc_id, path.name)
        except Exception as e: print("FAILED", path.name, e)

if __name__ == "__main__": main()
