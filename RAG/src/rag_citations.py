import os
import json
import numpy as np
import faiss
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from google import genai
from pypdf import PdfReader

# -----------------------------
# CONFIG
# -----------------------------
BASE_DIR = os.path.dirname(os.path.dirname(__file__))

INDEX_PATH = os.path.join(BASE_DIR, "indexes", "vector.index")
DOC_PATH = os.path.join(BASE_DIR, "data", "raw", "documents.json")

DATA_FOLDER = os.path.join(BASE_DIR, "data", "raw")
MODELS_FOLDER = os.path.join(BASE_DIR, "models")

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
TOP_K = 3

# -----------------------------
# ENV
# -----------------------------
load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

client = genai.Client(api_key=GOOGLE_API_KEY)

# -----------------------------
# EMBEDDING MODEL
# -----------------------------
embedder = SentenceTransformer(
    "all-MiniLM-L6-v2",
    cache_folder=MODELS_FOLDER
)

# -----------------------------
# GLOBALS
# -----------------------------
index = None
chunk_docs = []

# -----------------------------
# LOAD FILES
# -----------------------------
def load_documents():
    docs = []

    if not os.path.exists(DATA_FOLDER):
        os.makedirs(DATA_FOLDER)
        return docs

    files = os.listdir(DATA_FOLDER)

    for file in files:
        path = os.path.join(DATA_FOLDER, file)

        # TXT
        if file.lower().endswith(".txt"):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    text = f.read()

                docs.append({
                    "source": file,
                    "page": "N/A",
                    "content": text
                })

            except Exception as e:
                print(f"Skipped {file}: {e}")

        # PDF
        elif file.lower().endswith(".pdf"):
            try:
                reader = PdfReader(path)

                for page_num, page in enumerate(reader.pages, start=1):
                    text = page.extract_text()

                    if text and text.strip():
                        docs.append({
                            "source": file,
                            "page": page_num,
                            "content": text
                        })

            except Exception as e:
                print(f"Skipped {file}: {e}")

    return docs

# -----------------------------
# CHUNKING
# -----------------------------
def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    chunks = []
    start = 0

    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        start += size - overlap

    return chunks

# -----------------------------
# PREPARE CHUNKS
# -----------------------------
def prepare_chunks(raw_docs):
    prepared = []

    for doc in raw_docs:
        chunks = chunk_text(doc["content"])

        for chunk in chunks:
            prepared.append({
                "source": doc["source"],
                "page": doc["page"],
                "content": chunk
            })

    return prepared

# -----------------------------
# BUILD / LOAD VECTOR STORE
# -----------------------------
def build_or_load_index():
    global index, chunk_docs

    # Load existing index
    if os.path.exists(INDEX_PATH) and os.path.exists(DOC_PATH):
        print("Loading existing vector store...")

        index = faiss.read_index(INDEX_PATH)

        with open(DOC_PATH, "r", encoding="utf-8") as f:
            chunk_docs = json.load(f)

        return index, chunk_docs

    # Build new index
    print("Creating new vector store...")

    raw_docs = load_documents()

    if not raw_docs:
        index = None
        chunk_docs = []
        return None, []

    chunk_docs = prepare_chunks(raw_docs)

    texts = [doc["content"] for doc in chunk_docs]

    vectors = embedder.encode(texts).astype("float32")

    dimension = vectors.shape[1]

    index = faiss.IndexFlatL2(dimension)
    index.add(vectors)

    os.makedirs(os.path.dirname(INDEX_PATH), exist_ok=True)

    faiss.write_index(index, INDEX_PATH)

    with open(DOC_PATH, "w", encoding="utf-8") as f:
        json.dump(chunk_docs, f, indent=2, ensure_ascii=False)

    print(f"Saved vectors: {index.ntotal}")

    return index, chunk_docs

# -----------------------------
# RETRIEVE TOP MATCHES
# -----------------------------
def retrieve(query, top_k=TOP_K):
    global index, chunk_docs

    if index is None:
        build_or_load_index()

    if index is None:
        return []

    q_vec = embedder.encode([query]).astype("float32")

    distances, indices = index.search(q_vec, top_k)

    results = []

    for i in indices[0]:
        if i < len(chunk_docs):
            results.append(chunk_docs[i])

    return results

# -----------------------------
# ASK RAG
# -----------------------------
def ask_rag(question):
    matches = retrieve(question)

    if not matches:
        return "No indexed documents found.", []

    context = ""

    for item in matches:
        context += f"""
[Source: {item['source']} | Page: {item['page']}]
{item['content']}
"""

    prompt = f"""
Use only the provided context.

Context:
{context}

Question:
{question}

Rules:
1. If answer not found, say: Not found in provided documents.
2. Keep answer concise.
3. Mention sources if useful.
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    return response.text, matches

# -----------------------------
# CLI MODE ONLY
# -----------------------------
if __name__ == "__main__":

    build_or_load_index()

    if index is None:
        print("No files found in data folder.")
        exit()

    print("-" * 60)

    while True:
        q = input("Ask Question (or exit): ")

        if q.lower() == "exit":
            break

        answer, matches = ask_rag(q)

        print("\nAnswer:\n")
        print(answer)

        print("\nSources Used:")

        shown = set()

        for item in matches:
            key = f"{item['source']} | Page {item['page']}"

            if key not in shown:
                print("-", key)
                shown.add(key)

        print("=" * 60)