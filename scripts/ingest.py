from app.loader import load_and_split_pdf
from app.vector_db import create_vectorstore

def main():
    documents = load_and_split_pdf()
    create_vectorstore(documents)
    print("✅ Vectorstore created successfully!")

if __name__ == "__main__":
    main()
