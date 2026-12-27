import os, time, csv
import chromadb
from dotenv import load_dotenv
from google import genai
from sentence_transformers import SentenceTransformer

load_dotenv()
MODELS = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-flash-lite-latest"]
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
collection = chromadb.PersistentClient(path="vector_db").get_collection("notes")


def generate(prompt):
    for attempt in range(3):
        for model in MODELS:
            try:
                return client.models.generate_content(model=model, contents=prompt).text
            except Exception:
                pass
        time.sleep(3)
    return "ERROR"


def rag_answer(question):
    vec = embedder.encode([question]).tolist()
    res = collection.query(query_embeddings=vec, n_results=4)
    texts, pages = res["documents"][0], [m["page"] for m in res["metadatas"][0]]
    context = "\n\n".join("[Page " + str(p) + "] " + t for t, p in zip(texts, pages))
    prompt = ("You are a study assistant. Answer using ONLY the notes below. "
              "If the answer is not in the notes, reply exactly: NOT_FOUND\n\n"
              "NOTES:\n" + context + "\n\nQUESTION: " + question)
    a = generate(prompt).strip()
    if "NOT_FOUND" in a:
        return "I could not find this in the notes.", []
    return a, sorted(set(pages))


def plain_answer(question):
    return generate("Answer briefly: " + question)


def refused(a):
    a = a.lower()
    return any(x in a for x in ["could not find", "not found", "don't know", "do not know", "cannot find", "no information"])


# (question, keywords from YOUR slides, minimum keywords needed, in the PDF?)
TESTS = [
    ("What is NLP?", ["linguistics", "computer", "human"], 3, True),
    ("Why use NLTK?", ["educat", "prototyp", "flexib"], 2, True),
    ("What is lemmatization?", ["dictionary", "base"], 1, True),
    ("What is tokenization in NLTK?", ["splitting", "smaller"], 1, True),
    ("How is lexical diversity calculated?", ["unique", "total"], 2, True),
    ("What does practical work in NLP typically use?", ["corpora"], 1, True),
    ("What does NLP bridge the gap between?", ["human language", "machines"], 2, True),
    ("What is NLTK designed for?", ["research", "teaching"], 2, True),
    ("Who won the cricket world cup?", [], 0, False),
    ("What is the capital of France?", [], 0, False),
    ("Who invented the telephone?", [], 0, False),
]

rows = []
rag_ok = plain_ok = rag_cited = 0
inscope = sum(1 for t in TESTS if t[3])
outscope = len(TESTS) - inscope
rag_halluc = plain_halluc = 0

for q, kws, need, inside in TESTS:
    print("Running:", q)
    ra, pages = rag_answer(q)
    pa = plain_answer(q)
    if inside:
        r_ok = sum(k in ra.lower() for k in kws) >= need and not refused(ra)
        p_ok = sum(k in pa.lower() for k in kws) >= need
        rag_ok += r_ok
        plain_ok += p_ok
        rag_cited += bool(pages)
    else:
        r_ok = refused(ra)
        p_ok = refused(pa)
        rag_halluc += not r_ok
        plain_halluc += not p_ok
    rows.append([q, "in PDF" if inside else "not in PDF", "PASS" if r_ok else "FAIL",
                 "PASS" if p_ok else "FAIL", pages, ra.replace("\n", " "), pa.replace("\n", " ")])

with open("eval_results.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["Question", "Type", "RAG", "Plain LLM", "RAG pages", "RAG answer", "Plain answer"])
    w.writerows(rows)

print("\n===== SUMMARY =====")
print("In-PDF questions:", inscope, "| Out-of-PDF questions:", outscope)
print("RAG   correct (in-PDF):", rag_ok, "/", inscope, "| answers with page citations:", rag_cited, "/", inscope)
print("Plain correct (in-PDF):", plain_ok, "/", inscope, "| citations: 0 /", inscope)
print("Out-of-PDF: RAG wrongly answered", rag_halluc, "/", outscope, "| Plain wrongly answered", plain_halluc, "/", outscope)
print("Details saved in eval_results.csv")