"""END-OF-DAY SCRIPT (mentor's roadmap). One run does three stages:
  I)   check the source pages for new PDFs, download them, send a mail
  II)  extract each new PDF (parsers + LLM) and write a CSV
  III) append to the database and record date, counts, is_appended and errors
Run: python daily_update.py            (add --check-only to stop after stage I)
"""
import argparse, csv, json, os, smtplib, time, traceback
from email.message import EmailMessage
from email.utils import parsedate_to_datetime
from urllib.parse import urljoin, urlparse, unquote
import requests
from bs4 import BeautifulSoup
import config
from common import connect, sha256

SOURCES, SEEN = config.DATA / "sources.json", config.DATA / "seen_urls.json"
UPDATES = config.DATA / "updates"; UPDATES.mkdir(exist_ok=True)
HEADERS = {"User-Agent": "PS1-student-project-pdf-checker"}

def send_mail(subject, body):
    user, pw, to = (os.getenv(k) for k in ("SMTP_USER", "SMTP_PASSWORD", "MAIL_TO"))
    if not (user and pw and to): print("Mail not configured. Subject:", subject, "\n", body); return False
    msg = EmailMessage(); msg["From"], msg["To"], msg["Subject"] = user, to, subject; msg.set_content(body)
    try:
        with smtplib.SMTP_SSL(os.getenv("SMTP_HOST", "smtp.gmail.com"), 465, timeout=30) as s:
            s.login(user, pw); s.send_message(msg)
        return True
    except Exception as e:
        print("Mail failed:", e); return False

def page_html(source):
    if source.get("render"):                      # pages that build their list with JavaScript
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            b = p.chromium.launch(); page = b.new_page(); page.goto(source["url"], wait_until="networkidle")
            html = page.content(); b.close(); return html
    r = requests.get(source["url"], headers=HEADERS, timeout=60); r.raise_for_status(); return r.text

def pdf_links(html, base, section=""):
    soup, out = BeautifulSoup(html, "html.parser"), []
    for a in soup.find_all("a", href=True):
        url = urljoin(base, a["href"])
        if not urlparse(url).path.lower().endswith(".pdf"): continue
        context = (a.get_text(" ") + " " + a.parent.get_text(" ") + " " + unquote(url)).lower()
        if section.lower() in context and url not in out: out.append(url)
    return out

# ---------------- stage I ----------------
def check_new(db):
    AVAILABLE_PDFS, NEW_PDFS, errors = [], [], []
    seen = json.loads(SEEN.read_text()) if SEEN.exists() else {}
    known = {r[0] for r in db.execute("SELECT file_hash FROM documents")}
    for source in json.loads(SOURCES.read_text()):
        try:
            links = pdf_links(page_html(source), source["url"], source.get("section", ""))
            if not links: errors.append(f'{source["url"]}: no PDF links found (check the URL, or set "render": true)')
        except Exception as e:
            errors.append(f'{source["url"]}: {e}'); continue
        for url in links:
            AVAILABLE_PDFS.append(url)
            if url in seen: continue          # NOTE: a file replaced under the same URL needs --recheck
            try:
                r = requests.get(url, headers=HEADERS, timeout=120); r.raise_for_status()
                if not r.content.startswith(b"%PDF"): raise ValueError("not a PDF")
                name = unquote(os.path.basename(urlparse(url).path))[-120:]
                path = config.PDF_DIR / name
                tmp = config.WORK / "download.pdf"; tmp.write_bytes(r.content); h = sha256(tmp)
                if h in known: seen[url] = h; continue
                if any(n["hash"] == h for n in NEW_PDFS): continue
                if path.exists() and sha256(path) != h: path = config.PDF_DIR / f"{h[:8]}_{name}"
                tmp.replace(path)
                lm = r.headers.get("Last-Modified")
                NEW_PDFS.append(dict(url=url, path=str(path), hash=h,
                    date_available=parsedate_to_datetime(lm).date().isoformat() if lm else time.strftime("%F")))
            except Exception as e:
                errors.append(f"{url}: {e}")
    SEEN.write_text(json.dumps(seen, indent=1))
    return AVAILABLE_PDFS, NEW_PDFS, errors

# ---------------- stages II and III ----------------
def extract_to_csv(db, new):
    """parse + LLM details for every new PDF. Returns the CSV path."""
    import parse, extract
    path = UPDATES / f"update_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    rows = []
    for item in new:
        row = dict(file_name=os.path.basename(item["path"]), path=item["path"], source_url=item["url"],
                   file_hash=item["hash"], date_available=item["date_available"], title="", doc_type="",
                   authority="", publication_date="", pages=0, review_hint="", extract_error="")
        try:
            res = parse.parse_document(item["path"])
            row.update(extract.extract_metadata("\n".join(p["body"] for p in res["pages"][:2])))
            row["pages"] = len(res["pages"])
            text = " ".join(p["body"] for p in res["pages"]).lower()
            row["review_hint"] = ", ".join(w for w in ("supersed", "amend", "addendum", "replace") if w in text)
        except Exception as e:
            row["extract_error"] = f"{type(e).__name__}: {e}"[:500]
        rows.append(row)
    write_csv(path, rows)
    return path

def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def update_database(db, csv_path):
    from build_index import add_document, next_id, reviewed_registry
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    seen = json.loads(SEEN.read_text()) if SEEN.exists() else {}
    frozen = [r["Document_id"] for r in reviewed_registry().values()]
    for row in rows:
        ok, error = False, row.get("extract_error", "")
        if not error:
            try:
                if db.execute("SELECT 1 FROM documents WHERE file_hash=%s", (row["file_hash"],)).fetchone():
                    error = "already in database"
                else:
                    add_document(db, row["path"], next_id(db, frozen), row["source_url"], row["date_available"])
                    ok = True
                seen[row["source_url"]] = row["file_hash"]      # failed files are retried next run
            except Exception as e:
                error = f"{type(e).__name__}: {e}"[:500]; traceback.print_exc()
        row.update(date_of_updation=time.strftime("%F %T"), is_appended=ok,
                   any_errors=bool(error) and not ok, error_details=error)
        db.execute("INSERT INTO update_log(file_name,is_appended,any_errors,error_details) VALUES (%s,%s,%s,%s)",
                   (row["file_name"], ok, row["any_errors"], error))
    count = sum(r["is_appended"] is True for r in rows)
    for row in rows: row["no_of_files_updated"] = count
    write_csv(csv_path, rows); SEEN.write_text(json.dumps(seen, indent=1))
    return rows

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--recheck", action="store_true", help="download every link again"); a = ap.parse_args()
    if a.recheck and SEEN.exists(): SEEN.unlink()
    db = connect()
    available, new, errors = check_new(db)
    print(f"available: {len(available)}  new: {len(new)}  errors: {len(errors)}")
    (UPDATES / "last_check.json").write_text(json.dumps(dict(available=available, new=new, errors=errors), indent=1))
    if not new:
        if errors: send_mail("PS1: PDF check had errors", "\n".join(errors))
        return
    send_mail(f"PS1: {len(new)} new PDF(s) found", "\n".join(f'{n["url"]} ({n["date_available"]})' for n in new))
    if a.check_only: return
    path = extract_to_csv(db, new)
    rows = update_database(db, path)
    send_mail(f"PS1: database update, {sum(r['is_appended'] is True for r in rows)}/{len(rows)} added",
        "\n".join(f"{r['file_name']}: added={r['is_appended']} {r['error_details']} {r['review_hint']}" for r in rows)
        + "\n\nReview new documents and version links.\nCSV: " + str(path)
        + ("\n\nCheck errors:\n" + "\n".join(errors) if errors else ""))

if __name__ == "__main__": main()
