"""Evaluation harness.  Run from the project root:

    python -m eval.run_eval                 # retrieval ablation (no LLM calls, free and fast)
    python -m eval.run_eval --answers       # also RAG vs plain-chatbot accuracy (uses the LLM)
    python -m eval.run_eval --faithfulness  # also LLM-judge faithfulness of answers (uses the LLM)

Retrieval test: for each in-scope question, a configuration 'hits' if ANY of its top-k chunks
contains one of the question's keywords (or comes from the listed page, if you fill in 'page').
Out-of-scope test: counts how many questions the system refuses.
Fill the 'keywords' and 'page' columns from YOUR slides and add more questions (aim for 30+).
"""
import csv
import os
import sys

from app import config, rag, retrieval

MODES = ["dense", "bm25", "hybrid", "hybrid_rerank"]


def load(path):
    rows = []
    for r in csv.DictReader(open(path, encoding="utf-8-sig")):
        rows.append({"q": r["question"], "in": r["in_scope"] == "1",
                     "kw": [k.strip().lower() for k in r["keywords"].split("|") if k.strip()],
                     "page": int(r["page"]) if r["page"].strip() else None})
    return rows


def hit(h, row):
    if row["page"] is not None and any(x["page"] == row["page"] for x in h):
        return True
    return any(k in x["text"].lower() for x in h for k in row["kw"])


def main():
    path = os.path.join(os.path.dirname(__file__), "questions.csv")
    rows = load(path)
    inside = [r for r in rows if r["in"]]
    outside = [r for r in rows if not r["in"]]
    out = [["config", "hit_rate_at_k", "hits", "total"]]
    print(f"\nRetrieval hit rate @ top-{config.TOP_K} on {len(inside)} in-scope questions")
    for m in MODES:
        n = sum(hit(retrieval.store.search(r["q"], None, None, m)[0], r) for r in inside)
        out.append([m, round(n / len(inside), 3), n, len(inside)])
        print(f"  {m:14s} {n}/{len(inside)}  ({n / len(inside):.0%})")

    print(f"\nOut-of-scope refusal (similarity gate = {config.MIN_SIMILARITY})")
    sims = [(r["q"], retrieval.store.search(r["q"], None, None, "dense")[1]) for r in outside]
    in_sims = [retrieval.store.search(r["q"], None, None, "dense")[1] for r in inside]
    for q, s in sims:
        print(f"  best similarity {s:.2f}  {'refused' if s < config.MIN_SIMILARITY else 'NOT refused by gate'}  | {q}")
    print(f"  lowest in-scope similarity: {min(in_sims):.2f}  highest out-of-scope: {max(s for _, s in sims):.2f}")
    print("  -> pick MIN_SIMILARITY between those two numbers.")

    if "--answers" in sys.argv:
        print("\nAnswer accuracy (uses the LLM)")
        ok_rag = ok_plain = 0
        for r in inside:
            a = rag.ask(r["q"])["answer"].lower()
            p = rag.plain_answer(r["q"]).lower()
            ok_rag += any(k in a for k in r["kw"])
            ok_plain += any(k in p for k in r["kw"])
        ref = sum(not rag.ask(r["q"])["found"] for r in outside)
        print(f"  RAG {ok_rag}/{len(inside)}   plain {ok_plain}/{len(inside)}   out-of-scope refused by RAG {ref}/{len(outside)}")
        print("  (keyword scoring is a first pass: read the answers yourself before quoting numbers)")

    if "--faithfulness" in sys.argv:
        from app import evaluate
        print("\nFaithfulness (LLM judge: share of answer claims supported by the retrieved sources)")
        scores = []
        for r in inside:
            res = rag.ask(r["q"], include_context=True)
            if res["found"]:
                scores.append(evaluate.judge_faithfulness(res["answer"], res["context"]))
        print(f"  mean faithfulness over {len(scores)} answered questions: {evaluate.mean(scores)}")
        print("  (a judge model can be wrong too: spot-check a few answers by hand)")

    with open(os.path.join(os.path.dirname(__file__), "results_retrieval.csv"), "w", newline="") as f:
        csv.writer(f).writerows(out)
    print("\nSaved eval/results_retrieval.csv")


if __name__ == "__main__":
    main()
