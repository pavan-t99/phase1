"""python unstructured_worker.py in.pdf out.json page page ...  -> {page: text with HTML tables}"""
import json, sys, tempfile, os
import fitz
from unstructured.partition.pdf import partition_pdf
src, out, pages = sys.argv[1], sys.argv[2], sys.argv[3:]
res = {}
for n in pages:
    one = fitz.open(); one.insert_pdf(fitz.open(src), from_page=int(n)-1, to_page=int(n)-1)
    path = os.path.join(tempfile.mkdtemp(), "p.pdf"); one.save(path)
    parts = partition_pdf(filename=path, strategy="hi_res", infer_table_structure=True, languages=["eng", "hin"])
    res[n] = "\n".join(getattr(e.metadata, "text_as_html", None) or str(e) for e in parts)
json.dump(res, open(out, "w"), ensure_ascii=False)
