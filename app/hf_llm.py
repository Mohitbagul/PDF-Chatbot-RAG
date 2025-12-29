import os
from huggingface_hub import InferenceClient
from dotenv import load_dotenv

load_dotenv()

HF_TOKEN = os.getenv("HF_TOKEN")
if not HF_TOKEN:
    raise RuntimeError("HF_TOKEN not found in .env file")

# Use ONLY conversational models for HF Inference API
MODELS = [
    "mistralai/Mistral-7B-Instruct-v0.2",
    "HuggingFaceH4/zephyr-7b-beta",
]

client = InferenceClient(token=HF_TOKEN)


def build_prompt(context: str, question: str) -> str:
    """
    Clean prompt.
    No instruction tokens.
    No question repetition.
    Answer-only enforcement.
    """
    return f"""
You are a helpful assistant.

Use ONLY the information from the context below to answer the question.
If the answer is not present in the context, say "Answer not found in the document".

Context:
{context}

Question:
{question}

Answer:
""".strip()


def query_hf_api(context: str, question: str) -> str:
    """
    Try models one by one.
    Return ONLY the answer text.
    """
    prompt = build_prompt(context, question)
    last_error = None

    for model in MODELS:
        try:
            print(f"🔹 Trying model: {model}")

            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                max_tokens=1500,
                temperature=0.1,
            )

            answer = response.choices[0].message.content.strip()

            # Safety cleanup
            if answer.lower().startswith("answer:"):
                answer = answer[len("answer:"):].strip()

            return answer

        except Exception as e:
            print(f"❌ Failed: {e}")
            last_error = e

    raise RuntimeError(f"All models failed. Last error: {last_error}")
