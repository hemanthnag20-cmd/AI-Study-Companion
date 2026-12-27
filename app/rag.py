import re

from . import config, llm, retrieval

REFUSAL = "I could not find this in the uploaded notes."
_NON_LATIN = re.compile(r"[^\x00-\u024F]")


def needs_translation(text):
    return bool(_NON_LATIN.search(text))


def to_english(text):
    return llm.generate("Translate to English. Output only the translation.\n\n" + text).strip()


def standalone_question(question, history):
    """Turns a follow-up like 'and why is it useful?' into a full question using the chat history."""
    if not history:
        return question
    convo = "\n".join(f"{h['role']}: {h['content']}" for h in history[-6:])
    out = llm.generate(
        "Rewrite the last question so it can be understood without the conversation. "
        "Output only the rewritten question.\n\nCONVERSATION:\n" + convo + "\n\nLAST QUESTION: " + question
    ).strip()
    return out or question


def _citation(n, hit):
    snippet = hit["text"][:300] + ("..." if len(hit["text"]) > 300 else "")
    return {"n": n, "doc": hit["doc_name"], "page": hit["page"], "snippet": snippet}


def ask(question, doc_ids=None, history=None, mode="hybrid_rerank", top_k=None, include_context=False):
    search_q = to_english(question) if needs_translation(question) else question
    search_q = standalone_question(search_q, history or [])
    hits, best = retrieval.store.search(search_q, doc_ids, top_k, mode)
    base = {"mode": mode, "search_query": search_q, "best_similarity": best, "retrieved": [_citation(i + 1, h) for i, h in enumerate(hits)]}
    if include_context:
        base["context"] = [h["text"] for h in hits]

    if not hits or (best is not None and best < config.MIN_SIMILARITY):
        return {**base, "answer": REFUSAL, "found": False, "citations": [], "reason": "retrieval below threshold"}

    sources = "\n\n".join(f"[{i + 1}] ({h['doc_name']}, page {h['page']}) {h['text']}" for i, h in enumerate(hits))
    prompt = (
        "You are a study assistant. Use ONLY the numbered sources below. "
        "Cite the sources you used inline like [1] or [2]. "
        "Answer in the same language as the QUESTION. Be clear and complete. "
        "If the sources do not contain the answer, reply exactly: NOT_FOUND\n\n"
        f"SOURCES:\n{sources}\n\nQUESTION: {question}"
    )
    answer = llm.generate(prompt).strip()
    if "NOT_FOUND" in answer:
        return {**base, "answer": REFUSAL, "found": False, "citations": [], "reason": "model found no answer in sources"}
    used = sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer) if 1 <= int(n) <= len(hits)})
    citations = [_citation(n, hits[n - 1]) for n in used] or [_citation(i + 1, h) for i, h in enumerate(hits[:3])]
    return {**base, "answer": answer, "found": True, "citations": citations, "reason": "answered"}


def plain_answer(question):
    return llm.generate("Answer briefly: " + question).strip()


def compare(question, doc_ids=None, mode="hybrid_rerank"):
    return {"rag": ask(question, doc_ids, mode=mode), "plain": plain_answer(question)}


def summarize(doc_ids=None, topic=None):
    if topic:
        hits, _ = retrieval.store.search(topic, doc_ids, 8, "hybrid")
    else:
        chunks = retrieval.store.all_chunks(doc_ids)
        step = max(1, len(chunks) // 30)
        hits = chunks[::step][:30]
    if not hits:
        return {"summary": "No notes to summarise.", "pages": []}
    notes = "\n\n".join(f"[Page {h['page']}] {h['text']}" for h in hits)
    text = llm.generate(
        "Using ONLY the notes below, write a structured study summary: 6 to 8 bullet points, "
        "then a short list of key terms with one-line definitions. Mention page numbers like (p. 12).\n\nNOTES:\n" + notes
    ).strip()
    return {"summary": text, "pages": sorted({h["page"] for h in hits})}
