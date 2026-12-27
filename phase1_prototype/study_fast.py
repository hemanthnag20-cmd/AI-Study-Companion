import re
import os, json
import chromadb
from dotenv import load_dotenv
from google import genai
from sentence_transformers import SentenceTransformer

load_dotenv()
import time
MODELS = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-flash-lite-latest"]
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

print("Loading... please wait")
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
db = chromadb.PersistentClient(path="vector_db")
collection = db.get_collection("notes")


def generate(prompt):
    last_error = None
    for attempt in range(3):
        for model in MODELS:
            try:
                resp = client.models.generate_content(model=model, contents=prompt)
                return resp.text
            except Exception as e:
                last_error = e
        time.sleep(3)
    return "The AI server is busy right now. Please try again in a minute."


def retrieve(text, n):
    vec = embedder.encode([text]).tolist()
    res = collection.query(query_embeddings=vec, n_results=n)
    return res["documents"][0], [m["page"] for m in res["metadatas"][0]]


def ask(question):
    texts, pages = retrieve(question, 4)
    context = "\n\n".join("[Page " + str(p) + "] " + t for t, p in zip(texts, pages))
    prompt = (
        "You are a study assistant. Answer the question using ONLY the notes below. "
        "Be clear and complete. If the answer is not in the notes, reply exactly: NOT_FOUND\n\n"
        "NOTES:\n" + context + "\n\nQUESTION: " + question
    )
    answer = generate(prompt).strip()
    if "NOT_FOUND" in answer:
        return "I could not find this in the notes.", []
    return answer, sorted(set(pages))


def ask_without_rag(question):
    return generate("Answer briefly: " + question)


def summarize(topic):
    texts, pages = retrieve(topic, 6)
    prompt = (
        "Write a clear summary in 5 bullet points using ONLY the notes below.\n\n"
        "NOTES:\n" + "\n\n".join(texts)
    )
    return generate(prompt), sorted(set(pages))


def quiz(topic):
    texts, pages = retrieve(topic, 6)
    notes = "\n\n".join(texts)
    prompt = (
        "Using ONLY the notes below, write 5 multiple choice questions that test understanding. "
        "Return ONLY valid JSON, a list of objects with keys: "
        "question, options (list of 4 strings), answer (one of A,B,C,D), explanation. "
        "Every answer must be directly supported by the notes.\n\nNOTES:\n" + notes
    )
    raw = generate(prompt).replace("```json", "").replace("```", "").strip()
    try:
        items = json.loads(raw)
    except Exception:
        return "Quiz format error, please try again.", []
    # checking step: ask the AI to verify each answer against the notes
    good = []
    for q in items:
        check = generate(
            "NOTES:\n" + notes + "\n\nQuestion: " + q["question"] + "\nOptions: "
            + str(q["options"]) + "\nClaimed correct answer: " + q["answer"]
            + "\n\nIs the claimed answer correct and supported by the notes? Reply only YES or NO."
        )
        if "YES" in check.upper():
            good.append(q)
    return good, sorted(set(pages))


while True:
    print("\n1 = Ask   2 = Summary   3 = Quiz   4 = RAG vs no-RAG   5 = Quit")
    c = input("Choose: ").strip()
    if c == "1":
        a, p = ask(input("Your question: "))
        print("\nANSWER:", a)
        if p:
            print("SOURCES: pages", p)
    elif c == "2":
        s, p = summarize(input("Topic: "))
        print("\nSUMMARY:\n", s, "\nSOURCES: pages", p)
    elif c == "3":
        items, p = quiz(input("Topic: "))
        if isinstance(items, str):
            print(items)
        else:
            print("\nVerified questions:", len(items), "| Sources: pages", p)
            for i, q in enumerate(items, 1):
                print("\nQ" + str(i) + ".", q["question"])
                for letter, opt in zip("ABCD", q["options"]):
                                        print("  " + letter + ")", re.sub(r"^[A-Da-d][\)\.\:]\s*", "", opt.strip()))
                print("  Answer:", q["answer"], "-", q["explanation"])
    elif c == "4":
        q = input("Question: ")
        print("\nWITHOUT RAG:", ask_without_rag(q))
        a, p = ask(q)
        print("\nWITH RAG:", a)
        if p:
            print("SOURCES: pages", p)
    elif c == "5":
        break