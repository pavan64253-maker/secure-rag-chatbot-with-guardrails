import os
from langchain_huggingface import HuggingFaceEmbeddings


def create_embedding_model():
    model_name = os.getenv(
        "EMBEDDING_MODEL",
        "sentence-transformers/all-MiniLM-L6-v2",
    )
    return HuggingFaceEmbeddings(model_name=model_name)
