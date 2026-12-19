import os
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_documents(documents):
    if not documents:
        raise ValueError("No documents available.")

    chunk_size = int(os.getenv("CHUNK_SIZE", "500"))
    chunk_overlap = int(os.getenv("CHUNK_OVERLAP", "50"))

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    return splitter.split_documents(documents)
