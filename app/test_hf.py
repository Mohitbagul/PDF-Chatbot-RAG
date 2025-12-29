import os
import requests
from dotenv import load_dotenv

load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")
HF_MODEL = "google/flan-t5-small"  # your model
API_URL = f"https://router.huggingface.co/api/models/{HF_MODEL}"

headers = {
    "Authorization": f"Bearer {HF_TOKEN}",
    "Content-Type": "application/json"
}

def query_hf_router(prompt):
    payload = {"inputs": prompt}
    response = requests.post(API_URL, headers=headers, json=payload)
    print("Status code:", response.status_code)
    print(response.text)
    if response.status_code != 200:
        raise RuntimeError(f"HF Router API Error {response.status_code}")
    return response.json()

if __name__ == "__main__":
    result = query_hf_router("What is VAT?")
    print(result)
