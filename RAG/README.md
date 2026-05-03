📄 RAG App (Streamlit + LlamaIndex)

A simple Retrieval-Augmented Generation (RAG) app where you can:

Upload documents
Build a vector index
Ask questions
Get answers with source citations
🚀 Features
📂 Upload documents (text-based)
🔍 Automatic chunking + embeddings
🧠 Vector index creation (local)
💬 Ask questions over your data
📌 Responses include citations
⚡ Lightweight Streamlit UI
🏗️ Project Structure
RAG/
│
├── app/
│   └── rag_streamlit.py        # Streamlit UI
│
├── src/
│   └── rag_citations.py        # Index + query logic
│
├── data/                       # Uploaded documents
├── indexes/                    # Stored vector index
├── models/                     # (optional future use)
├── notebooks/                  # experiments
│
├── requirements.txt
└── README.md
⚙️ Setup
1. Create environment
python -m venv .venv
source .venv/bin/activate   # Mac/Linux
.venv\Scripts\activate      # Windows
2. Install dependencies
pip install -r requirements.txt
▶️ Run the App
streamlit run app/rag_streamlit.py

👉 Open browser at:

http://localhost:8501
🧠 How it Works
Upload documents → stored in /data
Documents are:
chunked
embedded
Vector index saved to disk (/indexes)
User query:
converted to embedding
relevant chunks retrieved
LLM generates answer using retrieved context
Sources are returned as citations
📌 Key Functions

From src/rag_citations.py:

build_or_load_index()
→ Creates or loads vector index
ask_rag(query)
→ Retrieves context + generates answer
⚠️ Notes
Run using Streamlit, not python
Index is stored locally (no DB yet)
Works best with clean text documents
🔧 Future Improvements
Add vector DB (FAISS / Chroma)
Multi-file upload support
Better chunking strategy
Hybrid search (keyword + vector)
UI improvements
API deployment (FastAPI)
🧩 Tech Stack
LangChain / LlamaIndex
Gemini (LLM)
Streamlit
Local Vector Store
🧠 One-liner

Upload → Index → Ask → Retrieve → Answer (with citations)

📸 In Action

Below are snapshots of the RAG app workflow:

![Upload](RAG/1.jpg)
![Index](RAG/2.jpg)
![Query](RAG/3.jpg)
![Response](RAG/4.jpg)
