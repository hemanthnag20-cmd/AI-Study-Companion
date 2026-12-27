import math
import re
import threading

from . import config

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text):
    return _TOKEN.findall(text.lower())


class BM25:
    """Keyword ranking (Okapi BM25), written out so it can be explained line by line."""

    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.docs = [tokenize(d) for d in docs]
        self.n = len(self.docs)
        self.avg = sum(len(d) for d in self.docs) / max(1, self.n)
        self.tf, self.df = [], {}
        for d in self.docs:
            counts = {}
            for t in d:
                counts[t] = counts.get(t, 0) + 1
            self.tf.append(counts)
            for t in counts:
                self.df[t] = self.df.get(t, 0) + 1

    def scores(self, query):
        out = [0.0] * self.n
        for t in set(tokenize(query)):
            n = self.df.get(t, 0)
            if not n:
                continue
            idf = math.log(1 + (self.n - n + 0.5) / (n + 0.5))
            for i in range(self.n):
                f = self.tf[i].get(t, 0)
                if f:
                    norm = 1 - self.b + self.b * len(self.docs[i]) / (self.avg or 1)
                    out[i] += idf * f * (self.k1 + 1) / (f + self.k1 * norm)
        return out


def rrf(rank_lists, k=60):
    """Reciprocal Rank Fusion: merges several ranked lists of ids into one."""
    score = {}
    for ranking in rank_lists:
        for rank, cid in enumerate(ranking, start=1):
            score[cid] = score.get(cid, 0.0) + 1.0 / (k + rank)
    return sorted(score, key=score.get, reverse=True)


class Store:
    """ChromaDB for vectors + BM25 for keywords + optional cross-encoder reranker."""

    def __init__(self):
        self._lock = threading.Lock()
        self._embedder = self._col = self._reranker = None
        self._chunks = None
        self._bm25 = {}

    # --- lazy loading of the heavy libraries ---
    def embedder(self):
        with self._lock:
            if self._embedder is None:
                from sentence_transformers import SentenceTransformer
                self._embedder = SentenceTransformer(config.EMBED_MODEL)
            return self._embedder

    def reranker(self):
        with self._lock:
            if self._reranker is None:
                from sentence_transformers import CrossEncoder
                self._reranker = CrossEncoder(config.RERANK_MODEL)
            return self._reranker

    def col(self):
        with self._lock:
            if self._col is None:
                import chromadb
                client = chromadb.PersistentClient(path=config.CHROMA_PATH)
                self._col = client.get_or_create_collection("chunks")
            return self._col

    def embed(self, texts):
        return self.embedder().encode(texts, normalize_embeddings=True, show_progress_bar=False)

    # --- writing ---
    def add_document(self, doc_id, doc_name, chunks):
        """chunks: list of (page, text)"""
        texts = [t for _, t in chunks]
        vecs = self.embed(texts)
        for start in range(0, len(texts), 256):
            sl = slice(start, start + 256)
            self.col().add(
                ids=[f"{doc_id}:{i}" for i in range(len(texts))][sl],
                documents=texts[sl],
                embeddings=[v.tolist() for v in vecs[sl]],
                metadatas=[{"doc_id": doc_id, "doc_name": doc_name, "page": p} for p, _ in chunks][sl],
            )
        self._invalidate()

    def delete_document(self, doc_id):
        self.col().delete(where={"doc_id": doc_id})
        self._invalidate()

    def _invalidate(self):
        self._chunks = None
        self._bm25 = {}

    # --- reading ---
    def all_chunks(self, doc_ids=None):
        if self._chunks is None:
            res = self.col().get(include=["documents", "metadatas"])
            self._chunks = [
                {"id": i, "text": d, "doc_id": m["doc_id"], "doc_name": m["doc_name"], "page": m["page"]}
                for i, d, m in zip(res["ids"], res["documents"], res["metadatas"])
            ]
        if doc_ids is not None:  # [] means "no documents allowed", None means "all"
            wanted = set(doc_ids)
            return [c for c in self._chunks if c["doc_id"] in wanted]
        return list(self._chunks)

    def search(self, query, doc_ids=None, top_k=None, mode="hybrid_rerank"):
        """mode: dense | bm25 | hybrid | hybrid_rerank. Returns (hits, best_dense_similarity)."""
        import numpy as np
        top_k = top_k or config.TOP_K
        chunks = self.all_chunks(doc_ids)
        if not chunks:
            return [], 0.0
        by_id = {c["id"]: c for c in chunks}

        dense_ids, dense_sim = [], {}
        if mode != "bm25":
            qv = self.embed([query])[0]
            kw = dict(query_embeddings=[qv.tolist()], n_results=min(20, len(chunks)), include=["embeddings"])
            if doc_ids:
                kw["where"] = {"doc_id": {"$in": list(doc_ids)}}
            res = self.col().query(**kw)
            for cid, emb in zip(res["ids"][0], res["embeddings"][0]):
                dense_ids.append(cid)
                dense_sim[cid] = float(np.dot(qv, np.array(emb)))

        bm_ids = []
        if mode != "dense":
            key = tuple(sorted(doc_ids)) if doc_ids else ()
            if key not in self._bm25:
                self._bm25[key] = BM25([c["text"] for c in chunks])
            sc = self._bm25[key].scores(query)
            order = sorted(range(len(chunks)), key=lambda i: sc[i], reverse=True)[:20]
            bm_ids = [chunks[i]["id"] for i in order if sc[i] > 0]

        if mode == "dense":
            ranked = dense_ids
        elif mode == "bm25":
            ranked = bm_ids
        else:
            ranked = rrf([dense_ids, bm_ids])

        scores = {}
        if mode == "hybrid_rerank" and config.USE_RERANKER and ranked:
            cand = ranked[:10]
            ce = self.reranker().predict([(query, by_id[c]["text"]) for c in cand])
            scores = {c: float(s) for c, s in zip(cand, ce)}
            ranked = sorted(cand, key=lambda c: scores[c], reverse=True)

        hits = []
        for cid in ranked[:top_k]:
            c = dict(by_id[cid])
            c["dense_sim"] = dense_sim.get(cid)
            c["score"] = scores.get(cid)
            hits.append(c)
        best = max(dense_sim.values()) if dense_sim else None
        return hits, best


store = Store()
