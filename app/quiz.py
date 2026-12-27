import re

from . import learning, llm, retrieval

_LETTER = re.compile(r"^\s*[A-Da-d][\)\.\:]\s*")


def _clean(item):
    opts = [_LETTER.sub("", str(o)).strip() for o in item["options"]]
    idx = int(item["answer_index"])
    if len(opts) != 4 or not 0 <= idx <= 3:
        raise ValueError("bad question shape")
    return {"topic": str(item.get("topic") or "General").strip()[:60], "question": str(item["question"]).strip(),
            "options": opts, "answer_index": idx, "explanation": str(item.get("explanation", "")).strip(),
            "page": item.get("page") if isinstance(item.get("page"), int) else None}


def _verify(items, notes):
    """One call checks every question against the notes. Returns a list of booleans."""
    listing = "\n".join(
        f"{i + 1}. {q['question']} | options: {q['options']} | claimed correct index: {q['answer_index']}"
        for i, q in enumerate(items))
    raw = llm.generate(
        "NOTES:\n" + notes + "\n\nFor each question below, decide whether the claimed correct option is "
        "clearly supported by the NOTES and the other options are wrong. Reply with ONLY a JSON list of "
        f"{len(items)} booleans (true = supported).\n\n" + listing)
    verdicts = llm.parse_json(raw)
    return [bool(v) for v in verdicts][: len(items)] + [False] * max(0, len(items) - len(verdicts))


def generate_quiz(doc_ids=None, topic=None, n=5, user_id=None):
    adaptive = False
    if not topic:
        weak = learning.weakest_topics(1, user_id)
        if weak:
            topic, adaptive = weak[0], True
    if topic:
        hits, _ = retrieval.store.search(topic, doc_ids, 8, "hybrid")
    else:
        chunks = retrieval.store.all_chunks(doc_ids)
        step = max(1, len(chunks) // 8)
        hits = chunks[::step][:8]
    if not hits:
        return {"questions": [], "topic": topic, "adaptive": adaptive, "note": "No notes found."}
    notes = "\n\n".join(f"[Page {h['page']}] {h['text']}" for h in hits)
    raw = llm.generate(
        f"Using ONLY the notes below, write {n} multiple-choice questions that test understanding. "
        "Return ONLY a JSON list of objects with keys: topic (2 to 4 words), question, "
        "options (list of exactly 4 plain strings, no letters), answer_index (0 to 3), explanation, "
        "page (integer from the [Page n] labels). Every correct answer must be directly supported by the notes.\n\nNOTES:\n" + notes)
    items = []
    for it in llm.parse_json(raw):
        try:
            items.append(_clean(it))
        except (KeyError, ValueError, TypeError):
            continue
    if not items:
        return {"questions": [], "topic": topic, "adaptive": adaptive, "note": "The model returned no usable questions."}
    verdicts = _verify(items, notes)
    good = [q for q, ok in zip(items, verdicts) if ok]
    ids = learning.add_questions(good, doc_ids, user_id=user_id or 0)
    rows = learning.get_questions(ids)
    return {"questions": [learning.public_question(r) for r in rows], "topic": topic, "adaptive": adaptive,
            "generated": len(items), "verified": len(good)}
