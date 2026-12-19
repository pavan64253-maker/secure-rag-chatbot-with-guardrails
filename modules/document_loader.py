import os
import tempfile
from langchain_community.document_loaders import PyPDFLoader, TextLoader


def load_document(uploaded_file):
    extension = uploaded_file.name.rsplit(".", 1)[-1].lower()

    if extension not in ["pdf", "txt"]:
        raise ValueError("Only PDF and TXT files are supported.")

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            delete=False, suffix=f".{extension}"
        ) as temp_file:
            temp_file.write(uploaded_file.getvalue())
            temp_path = temp_file.name

        loader = (
            PyPDFLoader(temp_path)
            if extension == "pdf"
            else TextLoader(temp_path, encoding="utf-8")
        )

        documents = loader.load()

        if not documents or not any(d.page_content.strip() for d in documents):
            raise ValueError("Uploaded document is empty.")

        for document in documents:
            document.metadata["source"] = uploaded_file.name

        return documents

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
