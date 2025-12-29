import os
from langchain_community.vectorstores import FAISS
from app.embeddings import get_local_embeddings


def create_vectorstore(documents, vectorstore_dir):
    """
    Create and save a FAISS vectorstore for the given documents.
    """
    print("🔹 Creating vectorstore...")
    embeddings = get_local_embeddings()
    vectorstore = FAISS.from_documents(documents, embeddings)

    os.makedirs(vectorstore_dir, exist_ok=True)
    vectorstore.save_local(vectorstore_dir)

    print(f"✅ Vectorstore saved at {vectorstore_dir}")
    return vectorstore
