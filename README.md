PDF Text
   ↓
Embedding Model (MiniLM)
   ↓
FAISS Vector DB  ←── stored once



User Question
   ↓
Embedding Model (MiniLM)
   ↓
FAISS similarity search
   ↓
Top-k relevant chunks
   ↓
HF LLM (Mistral / LLaMA / etc.)
   ↓
Answer
