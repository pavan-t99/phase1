"""Choose method on practice questions, then report golden.  python evaluate.py [--answers]"""
import argparse, re, time
import numpy as np, pandas as pd
import config, rag

def load(path):
    G = pd.read_csv(path, dtype=str).fillna(""); out = []
    for _, r in G.iterrows():
        if "evidence" in G.columns: ev = {(a, int(b)) for a, b in re.findall(r"(DOC\d{3})\s*\|\s*page\s*(\d+)", r["evidence"])}
        else: ev = {(r["document_id"], int(float(r["page"])))} if r.get("document_id") else set()
        out.append(dict(qid=r.get("question_id") or r.get("qid"), type=r.get("type", ""),
                        question=r["question"], gold=r.get("gold_answer", ""), evidence=ev))
    return out

def metrics(hits, gold):
    got, gains, first = set(), [], 0
    for rank, h in enumerate(hits, 1):
        new = ({(h["doc"], p) for p in h["pages"]} & gold) - got
        got |= new; gains.append(int(bool(new)))
        if new and not first: first = rank
    ideal = sum(1 / np.log2(i + 2) for i in range(min(len(gold), config.TOP_K)))
    return dict(recall5=len(got) / len(gold), mrr=1 / first if first else 0,
                ndcg5=sum(g / np.log2(i + 2) for i, g in enumerate(gains)) / ideal)

def search_table(Q, label):
    rows = []
    for v in ("baseline", "fixed", "routed"):
        for m in rag.METHODS:
            for q in Q:
                if not q["evidence"]: continue
                t = time.time(); hits = rag.rerank(q["question"], rag.candidates(q["question"], v, m), m)
                rows.append(dict(variant=v, method=m, qid=q["qid"], ms=(time.time()-t)*1000, **metrics(hits, q["evidence"])))
    T = pd.DataFrame(rows).groupby(["variant", "method"])[["recall5", "mrr", "ndcg5", "ms"]].mean().round(3)
    T.to_csv(config.OUT / f"search_{label}.csv"); print(f"\n== {label} ==\n{T}"); return T

def answer_all(Q, v, m):
    f = config.OUT / f"answers_{v}_{m}_{config.LLM_PROVIDER}.csv"
    rows = pd.read_csv(f).to_dict("records") if f.exists() else []
    done = {r["qid"] for r in rows}
    for q in Q:
        if q["qid"] in done: continue
        t = time.time(); r = rag.ask(q["question"], v, m)
        rows.append(dict(qid=q["qid"], type=q["type"], question=q["question"], gold_answer=q["gold"],
            should_abstain=int(not q["evidence"]), **r["out"], seconds=round(time.time()-t, 2),
            contexts="\n---\n".join(h["parent"] for h in r["hits"]), human_grade=""))
        pd.DataFrame(rows).to_csv(f, index=False); print(q["qid"])
    A = pd.DataFrame(rows)
    print("abstained when should:", A[A.should_abstain == 1].abstain.astype(float).mean(),
          "| refused answerable:", A[A.should_abstain == 0].abstain.astype(float).mean())

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--answers", action="store_true"); a = ap.parse_args()
    practice, golden = load(config.DATA / "practice_questions_v1.csv"), load(config.DATA / "golden_questions_v1.csv")
    P = search_table(practice, "practice")
    new = P[P.index.get_level_values(0) != "baseline"]
    v, m = new[new.ndcg5 >= new.ndcg5.max() - config.TIE].ms.idxmin()
    print("Chosen on practice:", v, m)
    search_table(golden, "golden")
    if a.answers:
        for run in dict.fromkeys([("baseline", "hyb_bm25"), ("routed", "hyb_bm25"), (v, m)]): answer_all(golden, *run)
