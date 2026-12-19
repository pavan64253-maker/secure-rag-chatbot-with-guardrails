import os


def retrieve_documents(vector_store, question):
    top_k = int(os.getenv("TOP_K", "3"))
    return vector_store.similarity_search(question, k=top_k)
