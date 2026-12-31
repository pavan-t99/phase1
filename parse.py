"""Docling (main) + Unstructured (hard pages) + PyMuPDF (fallback). One cached JSON per file."""
import html, json, re, subprocess
import fitz
import config
from common import sha256, words

def html_rows(t):
    t = re.sub(r"</t[dh]>\s*<t[dh][^>]*>", " | ", t)
    return html.unescape(re.sub(r"<[^>]+>", "", re.sub(r"</tr>", "\n", t)))

def split_md(t):
    body, tables, cur = [], [], []
    for line in html.unescape(re.sub(r"<!--.*?-->", "", t)).split("\n"):
        if line.strip().startswith("|"):
            cells = [" ".join(c.split()) for c in line.strip().strip("|").split("|")]
            if not all(set(c) <= set("-: ") for c in cells): cur.append(" | ".join(cells))
        else:
            if cur: tables.append(cur); cur = []
            body.append(line)
    if cur: tables.append(cur)
    return "\n".join(body).strip(), tables

def pymupdf_pages(path):
    """old reader: text layer, Tesseract for scans. Used as baseline and fallback."""
    out = {}
    for n, page in enumerate(fitz.open(path), 1):
        text = page.get_text().strip()
        if len(text) < 100:
            png = str(config.WORK / "ocr.png"); page.get_pixmap(dpi=300).save(png)
            text = subprocess.run(["tesseract", png, "stdout", "-l", "eng+hin"],
                                  capture_output=True, text=True, check=True).stdout.strip()
        out[n] = text
    return out

def figure_pages(path):
    keys = []
    for n, page in enumerate(fitz.open(path), 1):
        area = page.rect.get_area()
        big = any(fitz.Rect(i["bbox"]).get_area() > 0.15 * area for i in page.get_image_info())
        if (big and len(page.get_text().strip()) >= 100) or len(page.get_drawings()) > 60: keys.append(n)
    return keys

def combine(docling, unstructured, base, hindi):
    pages = []
    for n in sorted(base):
        body, tables = split_md(docling.get(str(n), "")); source, extra = "docling", ""
        un = html_rows(unstructured.get(str(n), "")).strip()
        if hindi and len(un) > 100: body, tables, source = un, [], "unstructured"
        elif un:
            have = set(words(body + " ".join(r for t in tables for r in t)))
            extra = "\n".join(l for l in un.split("\n")
                              if words(l) and sum(w not in have for w in words(l)) / len(words(l)) > 0.5)
        if not body and not tables: body, source = base[n], "pymupdf_fallback"
        pages.append(dict(page=n, body=body, tables=tables, extra=extra, source=source))
    return pages

def run_worker(python, name, *args):
    r = subprocess.run([python, str(config.ROOT / "workers" / name), *map(str, args)],
                       capture_output=True, text=True)
    if r.returncode: raise RuntimeError(f"{name}: {r.stderr[-800:]}")

def parse_document(path):
    h = sha256(path); cache = config.WORK / f"{h}.json"
    if cache.exists(): return json.loads(cache.read_text())
    base = pymupdf_pages(path)
    dj, uj = config.WORK / f"{h}.docling.json", config.WORK / f"{h}.unstructured.json"
    if not dj.exists(): run_worker(config.DOCLING_PYTHON, "docling_worker.py", path, dj)
    docling = json.loads(dj.read_text())
    text = " ".join(docling.values())
    hindi = len(re.findall(r"[\u0900-\u097F]", text)) > 0.3 * max(len(re.findall(r"\w", text)), 1)
    figs = figure_pages(path)
    hard = [n for n in base if hindi or n in figs or len(docling.get(str(n), "").strip()) < 200]
    if hard and not uj.exists(): run_worker(config.UNSTRUCTURED_PYTHON, "unstructured_worker.py", path, uj, *hard)
    un = json.loads(uj.read_text()) if uj.exists() else {}
    res = dict(pages=combine(docling, un, base, hindi), figures=figs, baseline=base)
    cache.write_text(json.dumps(res, ensure_ascii=False))
    return json.loads(cache.read_text())
