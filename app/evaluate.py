"""LLM-as-judge faithfulness: what fraction of the claims in an answer are supported by its sources?"""
from . import llm


def judge_faithfulness(answer, context_texts):
    sources = "\n\n".join(f"[{i + 1}] {t}" for i, t in enumerate(context_texts))
    raw = llm.generate(
        "You are a strict fact checker. Split the ANSWER into its individual factual claims. "
        "Count how many claims are directly supported by the SOURCES. Reply with ONLY JSON: "
        '{"claims": <int>, "supported": <int>}\n\nSOURCES:\n' + sources + "\n\nANSWER:\n" + answer)
    d = llm.parse_json(raw)
    claims, ok = int(d["claims"]), int(d["supported"])
    if claims <= 0:
        return None
    return min(1.0, ok / claims)


def mean(scores):
    vals = [s for s in scores if s is not None]
    return round(sum(vals) / len(vals), 3) if vals else None
