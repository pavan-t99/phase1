"""Ask questions.  python main.py "Within how many hours is an SOS grievance resolved?"   (no text = chat)"""
import json, sys
import rag

def show(q):
    r = rag.ask(q)
    print(json.dumps(r["out"], indent=2, ensure_ascii=False))
    for i, h in enumerate(r["hits"], 1): print(f'[{i}] {h["doc"]} page {h["pages"]}: {h["title"][:80]}')

if __name__ == "__main__":
    if len(sys.argv) > 1: show(" ".join(sys.argv[1:]))
    else:
        while (q := input("\nQuestion (empty to stop): ").strip()): show(q)
