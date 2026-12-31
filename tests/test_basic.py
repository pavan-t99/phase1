import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
from parse import combine, split_md
from daily_update import pdf_links

def test_table_split():
    body, tables = split_md("Head\n| a | b |\n|---|---|\n| 1 | 2 |")
    assert body == "Head" and tables == [["a | b", "1 | 2"]]

def test_fallback_keeps_page():
    assert combine({}, {}, {1: "old text"}, False)[0]["source"] == "pymupdf_fallback"

def test_links():
    html = '<li>Grievance <a href="/a.pdf">x</a></li><a href="b.html">y</a>'
    assert pdf_links(html, "https://e.org/d/", "grievance") == ["https://e.org/a.pdf"]
