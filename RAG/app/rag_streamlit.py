import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
import streamlit as st
from src.rag_citations import build_or_load_index, ask_rag

# -----------------------------------
# PATHS
# -----------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FOLDER = os.path.join(BASE_DIR, "data")
INDEX_FILE = os.path.join(BASE_DIR, "vector.index")
DOCS_FILE = os.path.join(BASE_DIR, "documents.json")

# -----------------------------------
# PAGE CONFIG
# -----------------------------------
st.set_page_config(
    page_title="Anubhav RAG Assistant",
    page_icon="🤖",
    layout="wide"
)

# -----------------------------------
# HELPERS
# -----------------------------------
def clear_saved_index():
    if os.path.exists(INDEX_FILE):
        os.remove(INDEX_FILE)

    if os.path.exists(DOCS_FILE):
        os.remove(DOCS_FILE)


@st.cache_resource
def load_rag():
    return build_or_load_index()


# -----------------------------------
# SESSION STATE
# -----------------------------------
if "history" not in st.session_state:
    st.session_state.history = []

# -----------------------------------
# TITLE
# -----------------------------------
st.title("🤖 Anubhav's RAG Assistant")
st.caption("Upload Files + Chat History + FAISS + Gemini")

# -----------------------------------
# SIDEBAR
# -----------------------------------
with st.sidebar:

    st.header("📂 Upload Documents")

    uploaded_files = st.file_uploader(
        "Upload TXT or PDF files",
        type=["txt", "pdf"],
        accept_multiple_files=True
    )

    if uploaded_files:

        if not os.path.exists(DATA_FOLDER):
            os.makedirs(DATA_FOLDER)

        for file in uploaded_files:
            save_path = os.path.join(DATA_FOLDER, file.name)

            with open(save_path, "wb") as f:
                f.write(file.getbuffer())

        st.success("Files uploaded.")

    st.divider()

    if st.button("🔄 Rebuild Index"):

        clear_saved_index()
        load_rag.clear()
        load_rag()

        st.success("Index rebuilt.")

    if st.button("🗑 Clear Chat History"):
        st.session_state.history = []
        st.success("Chat history cleared.")

    st.divider()

    try:
        index, chunk_docs = load_rag()

        if index is not None:
            st.info(f"Chunks Loaded: {index.ntotal}")
        else:
            st.warning("No indexed data found.")

    except:
        st.warning("Index not ready.")

# -----------------------------------
# QUESTION INPUT
# -----------------------------------
question = st.text_input(
    "Ask a question:",
    placeholder="Example: What is Kubernetes?"
)

if st.button("Ask"):

    if not question.strip():
        st.warning("Please enter a question.")

    else:
        try:
            with st.spinner("Thinking..."):

                answer, matches = ask_rag(question)

            shown = set()
            sources = []

            for item in matches:
                key = f"{item['source']} | Page {item.get('page', 'N/A')}"

                if key not in shown:
                    sources.append(key)
                    shown.add(key)

            # Save to history
            st.session_state.history.append({
                "question": question,
                "answer": answer,
                "sources": sources
            })

        except Exception as e:
            st.error(f"Query Error: {str(e)}")

# -----------------------------------
# DISPLAY HISTORY
# -----------------------------------
if st.session_state.history:

    st.subheader("💬 Chat History")

    for i, chat in enumerate(reversed(st.session_state.history), start=1):

        with st.container():
            st.markdown(f"### 🧑 You: {chat['question']}")
            st.markdown(f"**🤖 Answer:** {chat['answer']}")

            if chat["sources"]:
                st.markdown("**📚 Sources:**")
                for src in chat["sources"]:
                    st.write("• " + src)

            st.divider()