# AI Study Companion

An AI exam-preparation platform for university courses. Students upload notes (text or scanned PDFs) and get
**cited answers, adaptive quizzes, practice papers and a study plan**. Teachers share course material and see which
topics the class struggles with. Built on a Retrieval-Augmented Generation (RAG) pipeline and measured against a
plain chatbot.

## Features

| Area | What it does |
|---|---|
| Accounts | Student and teacher roles, password hashing (PBKDF2), signed expiring tokens, per-user data isolation |
| Documents | Multi-PDF knowledge base, teacher-shared course material, OCR for scanned pages (Gemini vision) |
| Retrieval | Sentence-aware chunking, BM25 + vector search merged by Reciprocal Rank Fusion, cross-encoder reranking |
| Answers | Inline citations with document, page and snippet; refusal when the notes do not contain the answer |
| Conversation | Follow-up questions rewritten using chat history; Kannada and Hindi questions; voice input and read-aloud |
| Comparison | Side-by-side RAG vs plain chatbot, switchable retrieval modes for live ablation demos |
| Practice | Verified quizzes; adaptive topic targeting; spaced repetition (Leitner boxes); Anki flashcard export |
| Exams | Question-paper generator with a marks distribution and an answer outline for each question |
| Planning | Study planner from the exam date, giving more time to weak topics |
| Analytics | Student dashboard; teacher class view (topics where students struggle, no names); API latency (average, p95) |
| Evaluation | `python -m eval.run_eval`: retrieval ablation, RAG vs plain accuracy, LLM-judge faithfulness |
| Engineering | 37 unit tests, GitHub Actions CI, Dockerfile |

## Architecture

```
Browser (static/index.html)  --JSON-->  FastAPI (app/main.py)
   auth.py       passwords, signed tokens
   ingest.py     PDF -> pages (+OCR for scanned pages) -> sentence-aware chunks
   retrieval.py  ChromaDB vectors + BM25 + RRF + cross-encoder reranker
   rag.py        translate -> rewrite follow-up -> retrieve -> similarity gate -> cited answer
   quiz.py       generate JSON questions -> verify against notes
   exam.py       question papers   planner.py   study plans
   learning.py   SQLite: users, documents, questions, attempts, spaced repetition, analytics, request metrics
   evaluate.py   faithfulness judge   llm.py   Gemini with retry, fallback and OCR
```

## Run it

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env       (put your Gemini key in .env; set TEACHER_CODE if you want a teacher account)
uvicorn app.main:app --reload
```
Open http://127.0.0.1:8000, create an account, upload a PDF, and ask a question. The first upload and first
question load the models, so they are slower (the reranker downloads about 80 MB once).

## Smoke test (5 minutes)

1. `python -m unittest discover -s tests -v` prints `OK` (37 tests, no API key needed).
2. Register a student, upload `notes.pdf`, ask "What is NLP?" in each retrieval mode.
3. Ask something outside the notes. It must refuse.
4. Generate a quiz, answer one wrongly, then open the Dashboard and the Planner.
5. Register a teacher (needs `TEACHER_CODE`), tick "Share with all students" on an upload, log in as a student and confirm it is visible.
6. `python -m eval.run_eval` prints the retrieval ablation table.

## Honest limits

- The web app, OCR, accounts and the question-paper feature have unit tests for their logic but must be tested end to end on your machine.
- The similarity threshold (`MIN_SIMILARITY`) and the reranker should be tuned on your own question set (`eval/questions.csv`).
- Multilingual retrieval translates the question to English first, so the notes should be in English.
- OCR uses the Gemini API, so it costs API calls and is capped by `OCR_MAX_PAGES`.
- Evaluation questions are a starter set. Add your own and report your own numbers.
