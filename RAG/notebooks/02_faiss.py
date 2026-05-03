import os
import json
import numpy as np
import faiss
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import google.generativeai as genai
from pypdf import PdfReader

# -----------------------
# CONFIG
# -----------------------
DATA_FOLDER = "data"
INDEX_FILE = "vector.index"
DOCS_FILE = "documents.json"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
TOP_K = 3

# -----------------------
# LOAD ENV
# -----------------------
load_dotenv()

# -----------------------
# GEMINI SETUP
# -----------------------
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
model = genai.GenerativeModel("gemini-2.5-flash")

# -----------------------
# EMBEDDING MODEL
# -----------------------
embedder = SentenceTransformer(
    "all-MiniLM-L6-v2",
    cache_folder="models"
)

# -----------------------
# READ TXT + PDF FILES
# -----------------------
def load_files(folder):
    docs = []

    if not os.path.exists(folder):
        os.makedirs(folder)
        print("Created data folder. Add .txt or .pdf files and rerun.")
        return docs

    for file in os.listdir(folder):

        path = os.path.join(folder, file)

        # TXT
        if file.lower().endswith(".txt"):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    text = f.read()

                docs.append({
                    "source": file,
                    "content": text
                })

            except Exception as e:
                print(f"Skipped {file}: {e}")

        # PDF
        elif file.lower().endswith(".pdf"):
            try:
                reader = PdfReader(path)

                text = ""

                for page in reader.pages:
                    extracted = page.extract_text()

                    if extracted:
                        text += extracted + "\n"

                if text.strip():
                    docs.append({
                        "source": file,
                        "content": text
                    })

            except Exception as e:
                print(f"Skipped {file}: {e}")

    return docs

# -----------------------
# CHUNKING
# -----------------------
def chunk_text(text, chunk_size=500, overlap=100):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])

        start += chunk_size - overlap

    return chunks

# -----------------------
# PREPARE CHUNKS
# -----------------------
def prepare_chunks(raw_docs):
    final_chunks = []

    for doc in raw_docs:
        pieces = chunk_text(doc["content"], CHUNK_SIZE, CHUNK_OVERLAP)

        for piece in pieces:
            final_chunks.append({
                "source": doc["source"],
                "content": piece
            })

    return final_chunks

# -----------------------
# BUILD OR LOAD VECTOR STORE
# -----------------------
def build_or_load_index():

    if os.path.exists(INDEX_FILE) and os.path.exists(DOCS_FILE):

        print("Loading saved vector store...")

        index = faiss.read_index(INDEX_FILE)

        with open(DOCS_FILE, "r", encoding="utf-8") as f:
            chunk_docs = json.load(f)

        print("Loaded vectors:", index.ntotal)

        return index, chunk_docs

    print("Creating new vector store...")

    raw_docs = load_files(DATA_FOLDER)

    if not raw_docs:
        return None, []

    chunk_docs = prepare_chunks(raw_docs)

    texts = [x["content"] for x in chunk_docs]

    embeddings = embedder.encode(texts)

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)

    index.add(np.array(embeddings).astype("float32"))

    faiss.write_index(index, INDEX_FILE)

    with open(DOCS_FILE, "w", encoding="utf-8") as f:
        json.dump(chunk_docs, f, ensure_ascii=False, indent=2)

    print("Saved vectors:", index.ntotal)

    return index, chunk_docs

# -----------------------
# RETRIEVE TOP CHUNKS
# -----------------------
def retrieve(query, top_k=3):

    query_vector = embedder.encode([query]).astype("float32")

    distances, indices = index.search(query_vector, top_k)

    results = []

    for i in indices[0]:
        results.append(chunk_docs[i])

    return results

# -----------------------
# ASK RAG
# -----------------------
def ask_rag(question):

    matches = retrieve(question, TOP_K)

    context = ""

    for item in matches:
        context += f"[Source: {item['source']}]\n{item['content']}\n\n"

    prompt = f"""
Use only the context below.

Context:
{context}

Question:
{question}

If answer is not found in context, say:
Not found in documents.
"""

    response = model.generate_content(prompt)

    return response.text, matches

# -----------------------
# MAIN
# -----------------------
index, chunk_docs = build_or_load_index()

if index is None:
    print("No files found in data folder.")
    exit()

print("-" * 60)

while True:

    q = input("Ask Question (or exit): ")

    if q.lower() == "exit":
        break

    answer, matches = ask_rag(q)

    print("\nRetrieved Sources:")

    shown = set()

    for m in matches:
        if m["source"] not in shown:
            print("-", m["source"])
            shown.add(m["source"])

    print("\nAnswer:\n")
    print(answer)

    print("=" * 60)