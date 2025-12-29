# app/local_llm.py
from transformers import pipeline
from langchain_community.llms import HuggingFacePipeline
import os

def get_local_llm():
    """
    Returns a Hugging Face model wrapped in LangChain using HF Hub token.
    """
    pipe = pipeline(
        "text2text-generation",
        model="google/flan-t5-small",
        use_auth_token=os.getenv("HF_TOKEN"),  # load your HF token from .env
        device=-1  # CPU, change to 0 if using GPU
    )
    llm = HuggingFacePipeline(pipeline=pipe)
    return llm
