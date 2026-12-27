import re

_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def split_sentences(text):
    parts = [p.strip() for p in _SPLIT.split(text)]
    return [p for p in parts if len(p) > 1]


def chunk_page(text, max_chars=700, overlap_sentences=1, min_chars=40):
    """Sentence-aware chunking: never cuts a sentence in half, and repeats the
    last sentence(s) of a chunk at the start of the next one for context."""
    chunks, cur, size = [], [], 0
    for s in split_sentences(text):
        if cur and size + len(s) + 1 > max_chars:
            chunks.append(" ".join(cur))
            cur = cur[-overlap_sentences:] if overlap_sentences else []
            size = sum(len(x) + 1 for x in cur)
        cur.append(s)
        size += len(s) + 1
    if cur:
        chunks.append(" ".join(cur))
    return [c for c in chunks if len(c) >= min_chars]
