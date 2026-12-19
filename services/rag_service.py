from dotenv import load_dotenv

from modules.document_loader import load_document
from modules.embeddings import create_embedding_model
from modules.guardrails import validate_answer, validate_question
from modules.llm_engine import generate_answer
from modules.retriever import retrieve_documents
from modules.text_chunker import split_documents
from modules.vector_store import create_vector_store

load_dotenv()


class GuardrailError(ValueError):
    """Raised when an input or output violates guardrail checks."""


def _format_sources(documents):
    sources = []
    seen = set()

    for doc in documents:
        filename = doc.metadata.get("source", "Unknown")
        raw_page = doc.metadata.get("page")

        if isinstance(raw_page, int):
            page = raw_page + 1
        else:
            page = raw_page if raw_page is not None else "N/A"

        key = (filename, page)
        if key not in seen:
            seen.add(key)
            sources.append({"source": filename, "page": page})

    return sources


def index_document(uploaded_file, embedding_model=None):
    """Load, chunk, embed, and index an uploaded PDF/TXT document into FAISS."""
    if uploaded_file is None:
        raise ValueError("Please upload a document first.")

    documents = load_document(uploaded_file)
    chunks = split_documents(documents)

    if embedding_model is None:
        embedding_model = create_embedding_model()

    vector_store = create_vector_store(chunks, embedding_model)
    return vector_store, len(chunks)


def ask_question(vector_store, question):
    """Validate input, retrieve context, generate LLM answer, and validate output."""
    if vector_store is None:
        raise ValueError("No document has been indexed yet. Please process a document first.")

    is_valid_q, q_message = validate_question(question)
    if not is_valid_q:
        raise GuardrailError(q_message)

    retrieved_docs = retrieve_documents(vector_store, question)
    if not retrieved_docs:
        raise GuardrailError("Insufficient document context.")

    context = "\n\n".join(doc.page_content for doc in retrieved_docs).strip()
    if not context:
        raise GuardrailError("Insufficient document context.")

    try:
        raw_answer = generate_answer(question, context)
    except Exception as exc:
        raise RuntimeError(
            "Failed to generate an answer from the LLM. "
            "Ensure Ollama is running and the configured model (e.g., llama3.2) is pulled. "
            f"Details: {exc}"
        ) from exc

    is_valid_a, a_result = validate_answer(raw_answer, context)
    if not is_valid_a:
        raise GuardrailError(a_result)

    sources = _format_sources(retrieved_docs)
    return a_result, sources
