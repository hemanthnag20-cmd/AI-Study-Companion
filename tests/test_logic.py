"""Run with:  python -m unittest discover -s tests -v   (needs no API key and no internet)"""
import os
import tempfile
import time
import unittest

from app import chunking, config, learning, llm, quiz, rag, retrieval


class ChunkingTests(unittest.TestCase):
    def test_never_cuts_sentences_and_overlaps(self):
        text = " ".join(f"This is sentence number {i} about natural language processing." for i in range(30))
        chunks = chunking.chunk_page(text, max_chars=300)
        self.assertGreater(len(chunks), 3)
        for c in chunks:
            self.assertTrue(c.endswith("."))
            self.assertLessEqual(len(c), 420)
        # last sentence of chunk 0 is repeated at the start of chunk 1
        last = chunks[0].split(". ")[-1].rstrip(".")
        self.assertTrue(chunks[1].startswith(last))

    def test_short_fragments_dropped(self):
        self.assertEqual(chunking.chunk_page("Hi."), [])


class RetrievalLogicTests(unittest.TestCase):
    docs = ["Lemmatization converts words to their dictionary form.",
            "Tokenization splits text into words or sentences.",
            "NLTK is a Python library for natural language processing."]

    def test_bm25_ranks_keyword_match_first(self):
        s = retrieval.BM25(self.docs).scores("what is lemmatization")
        self.assertEqual(s.index(max(s)), 0)

    def test_bm25_unknown_word_scores_zero(self):
        self.assertEqual(sum(retrieval.BM25(self.docs).scores("zzzz")), 0)

    def test_rrf_prefers_items_ranked_high_in_both_lists(self):
        fused = retrieval.rrf([["a", "b", "c"], ["b", "a", "d"]])
        self.assertEqual(set(fused[:2]), {"a", "b"})
        self.assertEqual(fused[-1] in {"c", "d"}, True)

    def test_rrf_rescues_item_missed_by_one_list(self):
        fused = retrieval.rrf([["x", "y"], ["z", "x"]])
        self.assertEqual(fused[0], "x")
        self.assertIn("z", fused)


class JsonTests(unittest.TestCase):
    def test_parses_fenced_and_noisy_json(self):
        self.assertEqual(llm.parse_json('```json\n[1, 2]\n```'), [1, 2])
        self.assertEqual(llm.parse_json('Here you go: [true, false] thanks'), [True, False])
        with self.assertRaises(ValueError):
            llm.parse_json("no json here")


class FakeStore:
    def __init__(self, hits, best):
        self.hits, self.best = hits, best
        self.last_query = None

    def search(self, q, doc_ids=None, top_k=None, mode="hybrid_rerank"):
        self.last_query = q
        return self.hits, self.best

    def all_chunks(self, doc_ids=None):
        return self.hits


HITS = [{"id": "d:0", "text": "Lemmatization converts words to base form.", "doc_id": "d", "doc_name": "notes.pdf", "page": 12},
        {"id": "d:1", "text": "Stemming chops word endings.", "doc_id": "d", "doc_name": "notes.pdf", "page": 13}]


class RagTests(unittest.TestCase):
    def setUp(self):
        self._store, self._gen = retrieval.store, llm.generate

    def tearDown(self):
        retrieval.store, llm.generate = self._store, self._gen

    def test_answer_with_citations(self):
        retrieval.store = FakeStore(HITS, 0.7)
        llm.generate = lambda p, retries=3: "Lemmatization gives the dictionary form [1]."
        r = rag.ask("What is lemmatization?")
        self.assertTrue(r["found"])
        self.assertEqual([c["page"] for c in r["citations"]], [12])

    def test_model_not_found_means_refusal_without_citations(self):
        retrieval.store = FakeStore(HITS, 0.7)
        llm.generate = lambda p, retries=3: "NOT_FOUND"
        r = rag.ask("Who won the world cup?")
        self.assertFalse(r["found"])
        self.assertEqual(r["citations"], [])

    def test_low_similarity_refuses_without_calling_llm(self):
        retrieval.store = FakeStore(HITS, 0.01)

        def boom(*a, **k):
            raise AssertionError("LLM must not be called")
        llm.generate = boom
        r = rag.ask("Capital of France?")
        self.assertFalse(r["found"])
        self.assertEqual(r["answer"], rag.REFUSAL)

    def test_non_english_question_is_translated_for_search(self):
        fs = FakeStore(HITS, 0.7)
        retrieval.store = fs
        calls = []

        def fake(p, retries=3):
            calls.append(p)
            return "What is lemmatization?" if p.startswith("Translate") else "Answer [1]"
        llm.generate = fake
        rag.ask("ಲೆಮ್ಮಟೈಸೇಶನ್ ಎಂದರೇನು?")
        self.assertEqual(fs.last_query, "What is lemmatization?")

    def test_followup_is_rewritten_with_history(self):
        fs = FakeStore(HITS, 0.7)
        retrieval.store = fs
        llm.generate = lambda p, retries=3: "What is the use of NLTK?" if p.startswith("Rewrite") else "ok [1]"
        rag.ask("and what is its use?", history=[{"role": "user", "content": "What is NLTK?"}])
        self.assertEqual(fs.last_query, "What is the use of NLTK?")


class LearningAndQuizTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        config.DB_PATH = os.path.join(self.tmp, "t.db")
        self._store, self._gen = retrieval.store, llm.generate

    def tearDown(self):
        retrieval.store, llm.generate = self._store, self._gen

    def q(self, topic="Stemming", idx=1):
        return {"topic": topic, "question": f"Q about {topic}?", "options": ["a", "b", "c", "d"],
                "answer_index": idx, "explanation": "because", "page": 3}

    def test_leitner_box_moves_and_resets(self):
        now = 1_000_000.0
        [qid] = learning.add_questions([self.q()], [], now=now)
        r = learning.record_attempt(qid, 1, now=now)
        self.assertEqual((r["correct"], r["box"], r["next_review_in_days"]), (True, 1, 1))
        r = learning.record_attempt(qid, 1, now=now)
        self.assertEqual(r["box"], 2)
        r = learning.record_attempt(qid, 0, now=now)
        self.assertEqual((r["correct"], r["box"], r["next_review_in_days"]), (False, 0, 0))

    def test_due_questions_only_after_interval(self):
        now = 1_000_000.0
        [qid] = learning.add_questions([self.q()], [], now=now)
        learning.record_attempt(qid, 1, now=now)  # correct -> due in 1 day
        self.assertEqual(len(learning.due_questions(now=now + 3600)), 0)
        self.assertEqual(len(learning.due_questions(now=now + 2 * 86400)), 1)

    def test_weakest_topic_and_dashboard(self):
        ids = learning.add_questions([self.q("Stemming", 1), self.q("Corpora", 2)], [])
        learning.record_attempt(ids[0], 0)   # wrong
        learning.record_attempt(ids[1], 2)   # right
        self.assertEqual(learning.weakest_topics(1), ["Stemming"])
        d = learning.dashboard()
        self.assertEqual(d["attempts"], 2)
        self.assertEqual(d["accuracy"], 0.5)

    def test_public_question_hides_answer(self):
        [qid] = learning.add_questions([self.q()], [])
        pub = learning.public_question(learning.get_questions([qid])[0])
        self.assertNotIn("answer_index", pub)
        self.assertNotIn("explanation", pub)

    def test_quiz_keeps_only_verified_questions_and_cleans_letters(self):
        retrieval.store = FakeStore(HITS, 0.7)
        good = {"topic": "Lemmatization", "question": "What does lemmatization return?",
                "options": ["A) a dictionary form", "B) a random word", "C) a number", "D) a sentence"],
                "answer_index": 0, "explanation": "base form", "page": 12}
        bad = dict(good, question="A wrong question?", answer_index=2)

        def fake(p, retries=3):
            return "[true, false]" if p.startswith("NOTES:") else __import__("json").dumps([good, bad])
        llm.generate = fake
        r = quiz.generate_quiz(topic="lemmatization", n=2)
        self.assertEqual((r["generated"], r["verified"]), (2, 1))
        self.assertEqual(r["questions"][0]["options"][0], "a dictionary form")
        self.assertNotIn("answer_index", r["questions"][0])

    def test_adaptive_quiz_targets_weakest_topic(self):
        retrieval.store = FakeStore(HITS, 0.7)
        ids = learning.add_questions([self.q("Stemming", 1)], [])
        learning.record_attempt(ids[0], 0)
        seen = {}

        class Spy(FakeStore):
            def search(s, q, doc_ids=None, top_k=None, mode="x"):
                seen["q"] = q
                return HITS, 0.7
        retrieval.store = Spy(HITS, 0.7)
        llm.generate = lambda p, retries=3: "[]" if p.startswith("NOTES:") else "[]"
        r = quiz.generate_quiz(n=3)
        self.assertEqual(seen["q"], "Stemming")
        self.assertTrue(r["adaptive"])


if __name__ == "__main__":
    unittest.main()
