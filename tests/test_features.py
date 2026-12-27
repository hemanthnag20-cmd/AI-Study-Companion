import datetime as dt
import json
import os
import tempfile
import unittest

from app import auth, config, evaluate, exam, ingest, learning, llm, planner, retrieval

SECRET = b"test-secret"


class DbCase(unittest.TestCase):
    def setUp(self):
        config.DB_PATH = os.path.join(tempfile.mkdtemp(), "t.db")
        self._gen, self._store = llm.generate, retrieval.store

    def tearDown(self):
        llm.generate, retrieval.store = self._gen, self._store

    def q(self, topic="T", idx=0):
        return {"topic": topic, "question": f"Q {topic}?", "options": ["a", "b", "c", "d"], "answer_index": idx,
                "explanation": "why", "page": 1}


class AuthTests(unittest.TestCase):
    def test_password_hash_and_verify(self):
        h = auth.hash_password("correct horse")
        self.assertTrue(auth.verify_password("correct horse", h))
        self.assertFalse(auth.verify_password("wrong", h))
        self.assertNotIn("correct horse", h)

    def test_token_roundtrip_expiry_and_tamper(self):
        t = auth.make_token(7, "student", now=1000, secret=SECRET)
        self.assertEqual(auth.read_token(t, now=1500, secret=SECRET)["uid"], 7)
        self.assertIsNone(auth.read_token(t, now=1000 + 8 * 86400, secret=SECRET))      # expired
        self.assertIsNone(auth.read_token(t, now=1500, secret=b"other"))                # wrong secret
        payload, sig = t.split(".")
        forged = auth._b64(json.dumps({"uid": 1, "role": "teacher", "exp": 9e12}).encode()) + "." + sig
        self.assertIsNone(auth.read_token(forged, now=1500, secret=SECRET))             # tampered
        self.assertIsNone(auth.read_token("garbage", secret=SECRET))


class OcrTests(unittest.TestCase):
    def test_only_empty_pages_are_ocred_and_limit_respected(self):
        texts = ["A real page with plenty of text here.", "", "  ", "", "Another real page with enough text."]
        out, used = ingest.apply_ocr(texts, lambda i: f"png{i}".encode(), lambda png: "OCR " + png.decode(), max_pages=2)
        self.assertEqual(used, 2)
        self.assertEqual((out[1], out[2], out[3], out[0]), ("OCR png1", "OCR png2", "", texts[0]))

    def test_ocr_failure_is_skipped_not_fatal(self):
        def boom(png):
            raise RuntimeError("api down")
        out, used = ingest.apply_ocr(["", "x" * 30], lambda i: b"p", boom, 5)
        self.assertEqual((out, used), (["", "x" * 30], 0))

    def test_no_ocr_function_leaves_text(self):
        self.assertEqual(ingest.apply_ocr([""], lambda i: b"", None, 5), ([""], 0))


class PlannerTests(unittest.TestCase):
    today = dt.date(2026, 12, 1)
    topics = [{"topic": "Stemming", "accuracy": 0.2, "attempts": 5}, {"topic": "Corpora", "accuracy": 0.9, "attempts": 5}]

    def test_plan_shape(self):
        p = planner.make_plan(self.topics, 3, "2026-12-08", 90, today=self.today)
        self.assertEqual(len(p), 7)
        self.assertEqual(p[-1]["date"], "2026-12-07")
        self.assertIn("Light review", p[-1]["tasks"][0]["task"])
        self.assertIn("3 due", p[0]["tasks"][0]["task"])
        for d in p[:-1]:
            self.assertLessEqual(sum(t["minutes"] for t in d["tasks"]), 90 + 10)

    def test_weakest_topic_gets_more_blocks(self):
        p = planner.make_plan(self.topics, 0, "2026-12-15", 90, today=self.today)
        names = [t["task"] for d in p for t in d["tasks"] if t["task"].startswith("Study")]
        self.assertGreater(names.count("Study: Stemming"), names.count("Study: Corpora"))
        self.assertGreaterEqual(names.count("Study: Corpora"), 1)

    def test_past_date_rejected_and_no_topics_ok(self):
        with self.assertRaises(ValueError):
            planner.make_plan(self.topics, 0, "2026-11-01", today=self.today)
        self.assertTrue(planner.make_plan([], 0, "2026-12-05", today=self.today))


class ExamTests(DbCase):
    def test_paper_follows_spec_and_reports_shortfall(self):
        hits = [{"id": "d:0", "text": "NLP text", "doc_id": "d", "doc_name": "n.pdf", "page": 2}]

        class S:
            def all_chunks(s, d=None): return hits
            def search(s, *a, **k): return hits, 0.9
        retrieval.store = S()
        items = [{"marks": 2, "question": "Define NLP?", "answer_outline": "x", "pages": [2]},
                 {"marks": 2, "question": "Define corpus?", "answer_outline": "y", "pages": [2]},
                 {"marks": 10, "question": "Explain NLTK.", "answer_outline": "z", "pages": ["bad", 2]}]
        llm.generate = lambda p, retries=3: json.dumps(items)
        r = exam.generate_paper(["d"], [{"marks": 2, "count": 2}, {"marks": 5, "count": 1}, {"marks": 10, "count": 1}])
        self.assertEqual((r["requested"], r["produced"], r["total_marks"]), (4, 3, 14))
        self.assertEqual([q["no"] for q in r["paper"]], [1, 2, 3])
        self.assertEqual(r["paper"][2]["pages"], [2])

    def test_invalid_spec_rejected_and_empty_notes(self):
        with self.assertRaises(ValueError):
            exam.generate_paper(["d"], [{"marks": 99, "count": 1}])
        with self.assertRaises(ValueError):
            exam.generate_paper(["d"], [{"marks": 2, "count": 10}] * 3)

        class S:
            def all_chunks(s, d=None): return []
        retrieval.store = S()
        self.assertEqual(exam.generate_paper([])["paper"], [])


class AccountsAndIsolationTests(DbCase):
    def test_duplicate_email_rejected_and_case_insensitive(self):
        learning.create_user("A@x.com", "A", "h")
        with self.assertRaises(ValueError):
            learning.create_user("a@x.com", "A2", "h")
        self.assertEqual(learning.get_user_by_email("a@X.com")["name"], "A")

    def test_document_visibility(self):
        learning.add_document("mine", "m.pdf", 1, 1, owner_id=1)
        learning.add_document("theirs", "t.pdf", 1, 1, owner_id=2)
        learning.add_document("class", "c.pdf", 1, 1, owner_id=3, shared=1)
        self.assertEqual({d["id"] for d in learning.list_documents(1)}, {"mine", "class"})
        self.assertEqual(len(learning.list_documents()), 3)

    def test_chunk_filter_empty_list_means_nothing(self):
        s = retrieval.Store()
        s._chunks = [{"id": "a:0", "text": "x", "doc_id": "a", "doc_name": "a", "page": 1},
                     {"id": "b:0", "text": "y", "doc_id": "b", "doc_name": "b", "page": 1}]
        self.assertEqual(s.all_chunks([]), [])
        self.assertEqual(len(s.all_chunks(None)), 2)
        self.assertEqual([c["id"] for c in s.all_chunks(["b"])], ["b:0"])
        self.assertEqual(s.search("anything", [])[0], [])

    def test_cannot_answer_someone_elses_question(self):
        [qid] = learning.add_questions([self.q()], [], user_id=1)
        with self.assertRaises(KeyError):
            learning.record_attempt(qid, 0, user_id=2)
        self.assertTrue(learning.record_attempt(qid, 0, user_id=1)["correct"])

    def test_dashboard_and_weak_topics_are_per_user(self):
        a = learning.add_questions([self.q("Stemming", 0)], [], user_id=1)[0]
        b = learning.add_questions([self.q("Corpora", 0)], [], user_id=2)[0]
        learning.record_attempt(a, 3, user_id=1)
        learning.record_attempt(b, 0, user_id=2)
        self.assertEqual(learning.weakest_topics(1, 1), ["Stemming"])
        self.assertEqual(learning.weakest_topics(1, 2), [])
        self.assertEqual(learning.dashboard(user_id=1)["attempts"], 1)

    def test_class_dashboard_counts_students_only(self):
        s1 = learning.create_user("s1@x.com", "S1", "h", "student")
        s2 = learning.create_user("s2@x.com", "S2", "h", "student")
        t = learning.create_user("t@x.com", "T", "h", "teacher")
        for uid, choice in [(s1, 3), (s2, 3), (t, 0)]:
            qid = learning.add_questions([self.q("Stemming", 0)], [], user_id=uid)[0]
            learning.record_attempt(qid, choice, user_id=uid)
        cd = learning.class_dashboard()
        self.assertEqual(cd["active_students"], 2)
        self.assertEqual((cd["topics"][0]["attempts"], cd["topics"][0]["accuracy"]), (2, 0.0))

    def test_flashcards_export(self):
        learning.add_questions([dict(self.q("Stemming", 2), explanation="line1\nline2\ttab")], [], user_id=1)
        learning.add_questions([self.q("Other", 0)], [], user_id=2)
        rows = learning.flashcards_tsv(1).split("\n")
        self.assertEqual(len(rows), 1)
        front, back, topic = rows[0].split("\t")
        self.assertEqual((front, topic), ("Q Stemming?", "Stemming"))
        self.assertTrue(back.startswith("c | line1 line2 tab"))

    def test_latency_summary(self):
        for ms in [10, 20, 30, 40, 1000]:
            learning.log_request("/api/ask", 200, ms)
        learning.log_request("/api/documents/abc123", 404, 5)
        s = {r["route"]: r for r in learning.latency_summary()}
        self.assertEqual(s["/api/ask"]["count"], 5)
        self.assertEqual(s["/api/ask"]["p95_ms"], 1000)
        self.assertEqual(s["/api/documents/{id}"]["errors"], 1)
        self.assertEqual(learning.percentile([1, 2, 3, 4], 50), 2)


class FaithfulnessTests(DbCase):
    def test_score_and_edge_cases(self):
        llm.generate = lambda p, retries=3: '{"claims": 4, "supported": 3}'
        self.assertEqual(evaluate.judge_faithfulness("a", ["src"]), 0.75)
        llm.generate = lambda p, retries=3: '{"claims": 0, "supported": 0}'
        self.assertIsNone(evaluate.judge_faithfulness("a", ["src"]))
        llm.generate = lambda p, retries=3: '{"claims": 2, "supported": 9}'
        self.assertEqual(evaluate.judge_faithfulness("a", ["src"]), 1.0)
        self.assertEqual(evaluate.mean([0.5, None, 1.0]), 0.75)
        self.assertIsNone(evaluate.mean([None]))


if __name__ == "__main__":
    unittest.main()
