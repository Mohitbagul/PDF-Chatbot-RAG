import sys
from pathlib import Path
import streamlit as st
import tempfile
import shutil

# ---------------- ADD PROJECT ROOT TO PATH ----------------
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))
# ----------------------------------------------------------

from app.loader import load_and_split_pdf
from app.vector_db import create_vectorstore
from app.rag_chain import RAGChain

st.set_page_config(page_title="PDF Chatbot", layout="wide")

st.title("📄 PDF Chatbot ")
st.write("Upload a PDF and chat with it.")

# ---------------- SESSION STATE ----------------
if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "vectorstore_dir" not in st.session_state:
    st.session_state.vectorstore_dir = None
# ------------------------------------------------

# ---------------- PDF UPLOAD ----------------
uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])

if uploaded_file:
    if st.button("📄 Process PDF"):
        with st.spinner("Processing PDF..."):

            # Save uploaded PDF temporarily
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.read())
                pdf_path = tmp.name

            # Load & split PDF
            docs = load_and_split_pdf(pdf_path)

            # Create session-specific vectorstore
            vectorstore_dir = f"vectorstore/session_{id(st.session_state)}"

            # Clear old vectorstore if exists
            if st.session_state.vectorstore_dir:
                shutil.rmtree(st.session_state.vectorstore_dir, ignore_errors=True)

            vectorstore = create_vectorstore(docs, vectorstore_dir)

            # Save to session
            st.session_state.vectorstore_dir = vectorstore_dir
            st.session_state.rag_chain = RAGChain(vectorstore)
            st.session_state.chat_history = []  # reset chat

            st.success("✅ PDF processed successfully! Start chatting below.")
# ------------------------------------------------

# ---------------- CHAT UI ----------------
if st.session_state.rag_chain:
    user_query = st.text_input("💬 Ask a question from the PDF")

    if st.button("Ask") and user_query.strip():
        with st.spinner("Thinking..."):
            answer = st.session_state.rag_chain.run(user_query)

        # Save chat
        st.session_state.chat_history.append(
            {"role": "user", "content": user_query}
        )
        st.session_state.chat_history.append(
            {"role": "bot", "content": answer}
        )

    # Display chat history (ALL messages)
    st.markdown("---")
    st.markdown("### 💬 Chat History")

    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            st.markdown(f"**🧑 You:** {msg['content']}")
        else:
            st.markdown(f"**🤖 Bot:** {msg['content']}")
# ------------------------------------------------
