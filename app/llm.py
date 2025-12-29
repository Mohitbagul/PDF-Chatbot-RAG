from langchain_community.llms import HuggingFaceHub
from app.config import HF_TOKEN

def get_llm():
    return HuggingFaceHub(
        huggingfacehub_api_token=HF_TOKEN,
        repo_id="google/flan-t5-base",
        model_kwargs={
            "temperature": 0.2,
            "max_length": 512
        }
    )
