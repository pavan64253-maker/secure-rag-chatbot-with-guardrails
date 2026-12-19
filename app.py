import streamlit as st
from dotenv import load_dotenv

from modules.embeddings import create_embedding_model
from services.rag_service import GuardrailError, ask_question, index_document

load_dotenv()

st.set_page_config(
    page_title="Secure Enterprise Knowledge Assistant",
    page_icon="🔒",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading embedding model...")
def get_embedding_model():
    """Load the HuggingFace embedding model once per server session."""
    return create_embedding_model()


def _init_session_state():
    defaults = {
        "vector_store": None,
        "chunk_count": 0,
        "document_name": None,
        "messages": [],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _render_sources(sources):
    if not sources:
        return
    with st.expander("Sources"):
        for item in sources:
            filename = item.get("source", "Unknown")
            page = item.get("page", "N/A")
            st.write(f"- **{filename}** (Page: {page})")


def main():
    _init_session_state()

    st.title("Secure Enterprise Knowledge Assistant")
    st.caption(
        "Ask questions grounded exclusively in your uploaded documents, protected by prompt-injection and context guardrails."
    )

    with st.sidebar:
        st.header("Document Upload")
        uploaded_file = st.file_uploader(
            "Upload a PDF or TXT file",
            type=["pdf", "txt"],
            help="Supported formats: PDF and UTF-8 TXT.",
        )

        if st.button("Process Document", type="primary", use_container_width=True):
            if uploaded_file is None:
                st.warning("Please upload a PDF or TXT file before processing.")
            else:
                with st.spinner("Processing and indexing document..."):
                    try:
                        embedding_model = get_embedding_model()
                        vector_store, chunk_count = index_document(
                            uploaded_file,
                            embedding_model=embedding_model,
                        )
                        st.session_state["vector_store"] = vector_store
                        st.session_state["chunk_count"] = chunk_count
                        st.session_state["document_name"] = uploaded_file.name
                        st.success(
                            f"Indexed **{uploaded_file.name}** into **{chunk_count}** chunks."
                        )
                    except ValueError as exc:
                        st.error(f"Document error: {exc}")
                    except Exception as exc:
                        st.error(f"Failed to process document: {exc}")

        st.divider()

        if st.session_state["vector_store"] is not None:
            st.subheader("Indexed Document")
            st.write(f"**File:** {st.session_state['document_name']}")
            st.metric("Indexed Chunks", st.session_state["chunk_count"])
        else:
            st.info("No document indexed yet.")

        st.divider()

        if st.button("Clear Chat", use_container_width=True):
            st.session_state["messages"] = []
            st.rerun()

    for message in st.session_state["messages"]:
        with st.chat_message(message["role"]):
            if message.get("warning"):
                st.warning(message["content"])
            elif message.get("error"):
                st.error(message["content"])
            else:
                st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("sources"):
                _render_sources(message["sources"])

    question = st.chat_input("Ask a question about your uploaded document...")

    if question:
        st.session_state["messages"].append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            if st.session_state["vector_store"] is None:
                msg = "Please upload and process a document before asking questions."
                st.warning(msg)
                st.session_state["messages"].append(
                    {"role": "assistant", "content": msg, "warning": True}
                )
            else:
                with st.spinner("Searching document and generating answer..."):
                    try:
                        answer, sources = ask_question(
                            st.session_state["vector_store"],
                            question,
                        )
                        st.markdown(answer)
                        _render_sources(sources)
                        st.session_state["messages"].append(
                            {
                                "role": "assistant",
                                "content": answer,
                                "sources": sources,
                            }
                        )
                    except GuardrailError as exc:
                        warning_text = f"Guardrail triggered: {exc}"
                        st.warning(warning_text)
                        st.session_state["messages"].append(
                            {
                                "role": "assistant",
                                "content": warning_text,
                                "warning": True,
                            }
                        )
                    except RuntimeError as exc:
                        error_text = str(exc)
                        st.error(error_text)
                        st.session_state["messages"].append(
                            {
                                "role": "assistant",
                                "content": error_text,
                                "error": True,
                            }
                        )
                    except Exception as exc:
                        error_text = f"An unexpected error occurred: {exc}"
                        st.error(error_text)
                        st.session_state["messages"].append(
                            {
                                "role": "assistant",
                                "content": error_text,
                                "error": True,
                            }
                        )


if __name__ == "__main__":
    main()
