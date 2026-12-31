"""Routed chunking. docs: {doc_id: {"title","doc_type","pages":[...], "figures":{page: description}}}"""
import re
import numpy as np
from common import embed

QUESTION = re.compile(r"(?m)^\s*(?:#+\s*)?(?:(?:Q(?:ue(?:stion)?)?\s*\.?\s*)?\d{1,3}\s*[.):-]\s*|Q\s*[.):-]\s*)?[A-Z\u0900-\u097F][^\n]{8,250}\?\s*$")
HEADING = re.compile(r"(?m)^\s*(?:#{1,4}\s+[^\n]{3,100}|(?:(?:\d+(?:\.\d+)*\.?|Section\s+\w+|Annexure[\s-]*\w+|Chapter\s+\w+)[\s:.\-]+[A-Z][^\n]{2,90}|[A-Z][A-Z ,&()\-]{8,80}))$")

def cut(text, s, e, size, overlap=0):
    out, i = [], s
    while i < e:
        end = min(i+size, e)
        if end < e:
            c = max(text.rfind("\n", i+size//2, end), text.rfind(". ", i+size//2, end))
            if c > 0: end = c+1
        out.append((i, end))
        if end >= e: break
        i = max(end-overlap, i+1)
    return out

def make_chunks(docs, routed=True, figures=False):
    out = []
    def add(d, pg, kind, text, parent=None, search=None):
        if len(text.strip()) >= 30:
            out.append(dict(doc=d, pages=pg, kind=kind, text=text.strip(), parent=(parent or text).strip(),
                search=(docs[d]["title"] + "\n" + (search or text)).strip(), title=docs[d]["title"]))
    for d, info in docs.items():
        text, starts = "", []
        for p in info["pages"]:
            starts.append((len(text), p["page"])); text += p["body"] + "\n"
        def at(s, e):
            return [pg for i, (a, pg) in enumerate(starts)
                    if a < e and (starts[i+1][0] if i+1 < len(starts) else 10**9) > s]
        label = (info["title"] + " " + info["doc_type"]).lower()
        q = [m.start() for m in QUESTION.finditer(text)]
        h = [m.start() for m in HEADING.finditer(text)]
        if not routed:
            for s, e in cut(text, 0, len(text), 1200, 150): add(d, at(s, e), "fixed", text[s:e])
        elif q and (re.search("faq|frequently asked", label) or (len(q) >= 10 and len(q) > len(text)/2500)):
            for s, e in cut(text, 0, q[0], 1200): add(d, at(s, e), "faq_intro", text[s:e])
            for s, e in zip(q, q[1:] + [len(text)]):
                head = text[s:e].split("?")[0] + "?"
                for k, (a, b) in enumerate(cut(text, s, e, 5000)):
                    add(d, at(a, b), "faq", text[a:b] if k == 0 else head + "\n" + text[a:b])
        elif len(h) >= 2 and re.search("circular|memo|manual|guideline|notification|gazette|order|addendum|policy|scheme", label):
            marks, sections, start = sorted({0, *h}), [], 0
            for m in marks[1:] + [len(text)]:
                if m-start >= 300 or m == len(text): sections.append((start, m)); start = m
            for s, e in sections:
                for ps, pe in cut(text, s, e, 3000):
                    head = text[ps:pe].strip().split("\n")[0][:100]
                    for a, b in cut(text, ps, pe, 600, 80):
                        add(d, at(ps, pe), "hier", text[a:b], text[ps:pe], head + "\n" + text[a:b])
        else:
            spans = [p for m in re.finditer(r"[^.!?।\n]+(?:[.!?।]+|\n|$)", text) if m.group().strip()
                     for p in cut(text, m.start(), m.end(), 800)]
            if spans:
                V = embed(text[s:e] for s, e in spans); sim = (V[:-1]*V[1:]).sum(1)
                low = np.percentile(sim, 20) if len(sim) else 0
                a = spans[0][0]
                for i, (s, e) in enumerate(spans):
                    last = i == len(spans)-1
                    if last or e-a >= 1500 or (e-a >= 300 and sim[i] < low) or spans[i+1][1]-a > 1800:
                        add(d, at(a, e), "semantic", text[a:e])
                        if not last: a = spans[i+1][0]
    for d, info in docs.items():
        for p in info["pages"]:
            for rows in p["tables"]:
                head, group = rows[0], []
                for r in rows[1:]:
                    if group and len("\n".join([head, *group, r])) > 1200:
                        add(d, [p["page"]], "table", "\n".join([head, *group])); group = []
                    group.append(r)
                add(d, [p["page"]], "table", "\n".join([head, *group]))
            extra = p.get("extra", "")
            for s, e in cut(extra, 0, len(extra), 1200):
                add(d, [p["page"]], "extra", "[Text found on this page by a second reader]\n" + extra[s:e])
        if figures:
            for pg, desc in info.get("figures", {}).items():
                if desc.upper().strip(". ") != "NONE":
                    for s, e in cut(desc, 0, len(desc), 1200): add(d, [int(pg)], "figure", "[Figure on this page] " + desc[s:e])
    return out
