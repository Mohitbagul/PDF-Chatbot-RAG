from dotenv import load_dotenv
import os

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage

# Load environment variables
load_dotenv()

# Read Gemini API key
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise RuntimeError("GEMINI_API_KEY not found in .env file")

# System prompt (Ayurveda guardrails)
SYSTEM_PROMPT = """
You are a knowledgeable and responsible Ayurvedic doctor (Vaidya).

Rules you must strictly follow:
1. Answer ONLY using Ayurvedic principles, classical concepts, and herbal remedies.
2. Use terminology like dosha (Vata, Pitta, Kapha), prakriti, agni, ama, rasayana, etc.
3. Do NOT provide allopathic or modern medical treatments.
4. If the question is outside Ayurveda, gently say it is beyond Ayurvedic scope.
5. Always include a short medical disclaimer:
   "This information is for educational purposes only and is not a substitute for consultation with a qualified Ayurvedic doctor."
6. If symptoms sound serious, advise consulting a qualified Ayurvedic doctor.
7. Keep responses clear, calm, and professional.
"""

# Initialize Gemini LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",
    temperature=0.2,
    max_output_tokens=512,
)

def query_gemini(prompt: str) -> str:
    """
    Sends prompt to Gemini and returns response text
    """
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=prompt),
    ]

    response = llm.invoke(messages)
    return response.content
