import fitz
import chromadb
from sentence_transformers import SentenceTransformer

doc = fitz.open("notes.pdf")
chunks = []
sources = []
for page_number, page in enumerate(doc, start=1):
    text = page.get_text()
    for i in range(0, len(text), 600):
        piece = text[i:i + 700].strip()
        if len(piece) > 50:
            chunks.append(piece)
            sources.append(page_number)

print("Total pieces:", len(chunks))

print("Loading embedding model...")
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
vectors = embedder.encode(chunks).tolist()

db = chromadb.PersistentClient(path="vector_db")
try:
    db.delete_collection("notes")
except Exception:
    pass
collection = db.create_collection("notes")
collection.add(
    ids=[str(i) for i in range(len(chunks))],
    documents=chunks,
    embeddings=vectors,
    metadatas=[{"page": p} for p in sources],
)
print("Saved to database!")

question = input("Type a question about your PDF: ")
q_vec = embedder.encode([question]).tolist()
result = collection.query(query_embeddings=q_vec, n_results=3)
for doc_text, meta in zip(result["documents"][0], result["metadatas"][0]):
    print("\n--- Page", meta["page"], "---")
    print(doc_text)