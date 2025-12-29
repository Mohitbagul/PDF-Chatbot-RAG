from app.rag_chain import get_rag_chain

def main():
    print("🌿 Ayurvedic Chatbot (HF API + RAG)")
    print("Type 'exit' to quit\n")

    print("Initializing RAG chain...")
    qa_chain = get_rag_chain()
    print("RAG chain ready!")  # <-- If this doesn't print, it hangs here

    while True:
        query = input("You: ")
        if query.lower() in ["exit", "quit"]:
            break

        try:
            response = qa_chain.run(query)
            print("Bot:", response)
        except Exception as e:
            print("⚠️ Error:", e)

if __name__ == "__main__":
    main()
