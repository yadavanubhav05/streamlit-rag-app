import os
import numpy as np
import faiss
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import google.generativeai as genai

load_dotenv()

# -----------------------
# Gemini Setup
# -----------------------
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
model = genai.GenerativeModel("gemini-2.5-flash")
# -----------------------
# Sample Docs
# -----------------------
documents = [
    "Terraform is infrastructure as code tool by HashiCorp.",
    "Kubernetes is used for container orchestration.",
    "Jenkins is used for CI/CD pipelines.",
    "FAISS helps in vector similarity search.",
]

# -----------------------
# Embedding Model
# -----------------------
embedder = SentenceTransformer("all-MiniLM-L6-v2")

doc_embeddings = embedder.encode(documents)

# -----------------------
# FAISS Index
# -----------------------
dimension = doc_embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(np.array(doc_embeddings).astype("float32"))

# -----------------------
# Search Function
# -----------------------
def retrieve(query, top_k=2):
    query_vector = embedder.encode([query]).astype("float32")
    distances, indices = index.search(query_vector, top_k)

    results = []
    for i in indices[0]:
        results.append(documents[i])
    return results

# -----------------------
# Ask Function
# -----------------------
def ask_rag(question):
    chunks = retrieve(question)

    context = "\n".join(chunks)

    prompt = f"""
Use only below context.

Context:
{context}

Question:
{question}
"""

    response = model.generate_content(prompt)
    return response.text

# -----------------------
# CLI Loop
# -----------------------
while True:
    q = input("Ask Question (or exit): ")

    if q.lower() == "exit":
        break

    answer = ask_rag(q)
    print("\nAnswer:\n", answer)
    print("-" * 50)

print(doc_embeddings.shape)
print(index.ntotal)