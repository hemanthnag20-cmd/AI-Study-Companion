import os
import re
import shutil
import time
import uuid
from typing import List, Optional

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import auth, config, exam, ingest, learning, llm, planner, quiz, rag, retrieval

app = FastAPI(title="AI Study Companion")
os.makedirs(config.UPLOAD_DIR, exist_ok=True)


@app.exception_handler(llm.LLMUnavailable)
async def llm_down(_, exc):
    return JSONResponse(status_code=503, content={"detail": "The AI service is busy or unavailable. Try again in a minute."})


@app.middleware("http")
async def timing(request: Request, call_next):
    t = time.perf_counter()
    response = await call_next(request)
    if request.url.path.startswith("/api/"):
        learning.log_request(request.url.path, response.status_code, (time.perf_counter() - t) * 1000)
    return response


# ---------- auth ----------
def current_user(authorization: Optional[str] = Header(None)):
    data = auth.read_token(authorization[7:]) if authorization and authorization.startswith("Bearer ") else None
    user = learning.get_user(data["uid"]) if data else None
    if not user:
        raise HTTPException(401, "Please log in.")
    return user


def teacher_only(user=Depends(current_user)):
    if user["role"] != "teacher":
        raise HTTPException(403, "Teachers only.")
    return user


def allowed_ids(user, requested):
    """Only documents the user owns or that a teacher shared. [] means nothing is searchable."""
    mine = {d["id"] for d in learning.list_documents(user["id"])}
    return [i for i in requested if i in mine] if requested else sorted(mine)


class RegisterIn(BaseModel):
    email: str
    name: str
    password: str
    role: str = "student"
    invite_code: str = ""


class LoginIn(BaseModel):
    email: str
    password: str


def _session(user):
    return {"token": auth.make_token(user["id"], user["role"]),
            "user": {"id": user["id"], "name": user["name"], "email": user["email"], "role": user["role"]}}


@app.post("/api/auth/register")
def register(body: RegisterIn):
    if not re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", body.email) or len(body.password) < 8 or not body.name.strip():
        raise HTTPException(422, "Enter a valid email, a name, and a password of at least 8 characters.")
    if body.role not in ("student", "teacher"):
        raise HTTPException(422, "Role must be student or teacher.")
    if body.role == "teacher" and (not config.TEACHER_CODE or body.invite_code != config.TEACHER_CODE):
        raise HTTPException(403, "A valid teacher invite code is required.")
    try:
        uid = learning.create_user(body.email, body.name, auth.hash_password(body.password), body.role)
    except ValueError as e:
        raise HTTPException(409, str(e))
    return _session(learning.get_user(uid))


@app.post("/api/auth/login")
def login(body: LoginIn):
    user = learning.get_user_by_email(body.email)
    if not user or not auth.verify_password(body.password, user["pw_hash"]):
        raise HTTPException(401, "Wrong email or password.")
    return _session(user)


@app.get("/api/auth/me")
def me(user=Depends(current_user)):
    return {"id": user["id"], "name": user["name"], "email": user["email"], "role": user["role"]}


@app.get("/api/health")
def health():
    return {"ok": True, "models": config.MODELS, "reranker": config.USE_RERANKER, "ocr": config.OCR_ENABLED}


# ---------- documents ----------
@app.post("/api/upload")
def upload(files: List[UploadFile] = File(...), shared: bool = Form(False), user=Depends(current_user)):
    results = []
    share = bool(shared) and user["role"] == "teacher"
    for f in files:
        if not f.filename.lower().endswith(".pdf"):
            results.append({"name": f.filename, "error": "Only PDF files are supported."})
            continue
        doc_id = uuid.uuid4().hex[:10]
        path = os.path.join(config.UPLOAD_DIR, doc_id + ".pdf")
        with open(path, "wb") as out:
            shutil.copyfileobj(f.file, out)
        pages, ocr_used = ingest.extract_pages(path, llm.ocr_image if config.OCR_ENABLED else None, config.OCR_MAX_PAGES)
        chunks = ingest.build_chunks(pages)
        if not chunks:
            os.remove(path)
            results.append({"name": f.filename, "error": "No readable text found, even with OCR."})
            continue
        retrieval.store.add_document(doc_id, f.filename, chunks)
        learning.add_document(doc_id, f.filename, len(pages), len(chunks), user["id"], share, ocr_used)
        results.append({"id": doc_id, "name": f.filename, "pages": len(pages), "chunks": len(chunks),
                        "ocr_pages": ocr_used, "shared": share})
    return {"results": results}


@app.get("/api/documents")
def documents(user=Depends(current_user)):
    return learning.list_documents(user["id"])


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: str, user=Depends(current_user)):
    doc = learning.get_document(doc_id)
    if not doc or doc["owner_id"] != user["id"]:
        raise HTTPException(404, "Document not found.")
    retrieval.store.delete_document(doc_id)
    learning.delete_document(doc_id)
    path = os.path.join(config.UPLOAD_DIR, doc_id + ".pdf")
    if os.path.exists(path):
        os.remove(path)
    return {"deleted": doc_id}


# ---------- question answering ----------
class Turn(BaseModel):
    role: str
    content: str


class AskIn(BaseModel):
    question: str
    doc_ids: Optional[List[str]] = None
    history: Optional[List[Turn]] = None
    mode: str = "hybrid_rerank"


class SummIn(BaseModel):
    doc_ids: Optional[List[str]] = None
    topic: Optional[str] = None


@app.post("/api/ask")
def ask(body: AskIn, user=Depends(current_user)):
    hist = [t.model_dump() for t in body.history] if body.history else None
    return rag.ask(body.question, allowed_ids(user, body.doc_ids), hist, body.mode)


@app.post("/api/compare")
def compare(body: AskIn, user=Depends(current_user)):
    return rag.compare(body.question, allowed_ids(user, body.doc_ids), body.mode)


@app.post("/api/summarize")
def summarize(body: SummIn, user=Depends(current_user)):
    return rag.summarize(allowed_ids(user, body.doc_ids), body.topic)


# ---------- practice ----------
class QuizIn(BaseModel):
    doc_ids: Optional[List[str]] = None
    topic: Optional[str] = None
    n: int = 5


class AnswerIn(BaseModel):
    question_id: int
    choice: int


class Section(BaseModel):
    marks: int
    count: int


class ExamIn(BaseModel):
    doc_ids: Optional[List[str]] = None
    topic: Optional[str] = None
    sections: Optional[List[Section]] = None


class PlanIn(BaseModel):
    exam_date: str
    minutes_per_day: int = 90


@app.post("/api/quiz")
def make_quiz(body: QuizIn, user=Depends(current_user)):
    return quiz.generate_quiz(allowed_ids(user, body.doc_ids), body.topic, max(1, min(body.n, 10)), user["id"])


@app.post("/api/quiz/answer")
def answer(body: AnswerIn, user=Depends(current_user)):
    try:
        return learning.record_attempt(body.question_id, body.choice, user_id=user["id"])
    except KeyError:
        raise HTTPException(404, "Unknown question")


@app.get("/api/quiz/review")
def review(user=Depends(current_user)):
    return {"questions": [learning.public_question(r) for r in learning.due_questions(5, user_id=user["id"])]}


@app.post("/api/exam")
def make_exam(body: ExamIn, user=Depends(current_user)):
    try:
        sections = [s.model_dump() for s in body.sections] if body.sections else None
        return exam.generate_paper(allowed_ids(user, body.doc_ids), sections, body.topic)
    except ValueError as e:
        raise HTTPException(422, str(e))


@app.post("/api/plan")
def plan(body: PlanIn, user=Depends(current_user)):
    try:
        days = planner.make_plan(learning.topic_stats(user["id"]), len(learning.due_questions(1000, user_id=user["id"])),
                                 body.exam_date, max(30, min(body.minutes_per_day, 480)))
    except ValueError as e:
        raise HTTPException(422, str(e))
    return {"days": days, "based_on_topics": len(learning.topic_stats(user["id"]))}


@app.get("/api/flashcards.tsv")
def flashcards(user=Depends(current_user)):
    return PlainTextResponse(learning.flashcards_tsv(user["id"]), media_type="text/tab-separated-values",
                             headers={"Content-Disposition": "attachment; filename=flashcards.tsv"})


@app.get("/api/dashboard")
def dashboard(user=Depends(current_user)):
    return learning.dashboard(user_id=user["id"])


# ---------- teacher ----------
@app.get("/api/class/dashboard")
def class_dashboard(user=Depends(teacher_only)):
    return learning.class_dashboard()


@app.get("/api/metrics")
def metrics(user=Depends(teacher_only)):
    return {"routes": learning.latency_summary()}


app.mount("/", StaticFiles(directory="static", html=True), name="static")
