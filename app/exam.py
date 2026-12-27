from . import llm, retrieval

DEFAULT_SECTIONS = [{"marks": 2, "count": 5}, {"marks": 5, "count": 3}, {"marks": 10, "count": 1}]


def _validate(sections):
    clean = []
    for s in sections:
        m, c = int(s["marks"]), int(s["count"])
        if not (1 <= m <= 20 and 1 <= c <= 10):
            raise ValueError("marks must be 1 to 20 and count 1 to 10 per section")
        clean.append({"marks": m, "count": c})
    if not clean or sum(s["count"] for s in clean) > 25:
        raise ValueError("a paper can have at most 25 questions")
    return clean


def generate_paper(doc_ids=None, sections=None, topic=None):
    sections = _validate(sections or DEFAULT_SECTIONS)
    if topic:
        hits, _ = retrieval.store.search(topic, doc_ids, 12, "hybrid")
    else:
        chunks = retrieval.store.all_chunks(doc_ids)
        step = max(1, len(chunks) // 20)
        hits = chunks[::step][:20]
    if not hits:
        return {"paper": [], "total_marks": 0, "note": "No notes found."}
    notes = "\n\n".join(f"[Page {h['page']}] {h['text']}" for h in hits)
    spec = "; ".join(f"{s['count']} question(s) of {s['marks']} marks" for s in sections)
    raw = llm.generate(
        "You are an examiner. Using ONLY the notes below, set a question paper with: " + spec + ". "
        "Longer-mark questions must need longer answers. Return ONLY a JSON list of objects with keys: "
        "marks (integer), question, answer_outline (the key points a good answer must contain, from the notes), "
        "pages (list of integers from the [Page n] labels).\n\nNOTES:\n" + notes)
    items = llm.parse_json(raw)
    paper, no = [], 1
    for s in sections:
        pool = [it for it in items if int(it.get("marks", 0)) == s["marks"]][: s["count"]]
        for it in pool:
            paper.append({"no": no, "marks": s["marks"], "question": str(it["question"]).strip(),
                          "answer_outline": str(it.get("answer_outline", "")).strip(),
                          "pages": [p for p in it.get("pages", []) if isinstance(p, int)]})
            no += 1
    asked = sum(s["count"] for s in sections)
    return {"paper": paper, "total_marks": sum(p["marks"] for p in paper), "requested": asked, "produced": len(paper)}
