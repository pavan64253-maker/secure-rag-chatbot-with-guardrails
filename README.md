# Secure RAG Chatbot with Guardrails

A local-first **Secure Enterprise Knowledge Assistant** built with Streamlit, LangChain, FAISS, HuggingFace embeddings (`all-MiniLM-L6-v2`), and Ollama (`llama3.2`). It lets users upload PDF or TXT documents and ask grounded questions protected by input/output guardrails and prompt-injection defenses.

## Architecture

```text
secure-rag-chatbot/
├── app.py                     # Streamlit UI & session state management
├── requirements.txt           # Python dependencies
├── .env                       # Model, chunking, and retrieval configuration
├── .gitignore                 # Ignore rules for caches, venvs, and local indexes
├── README.md                  # Project documentation
├── modules/
│   ├── __init__.py
│   ├── document_loader.py     # PDF/TXT loading with temp-file cleanup
│   ├── text_chunker.py        # Recursive character chunking
│   ├── embeddings.py          # HuggingFace all-MiniLM-L6-v2 embeddings
│   ├── vector_store.py        # FAISS creation, saving, and safe loading
│   ├── retriever.py           # Top-K similarity search
│   ├── llm_engine.py          # Ollama ChatOllama invocation
│   └── guardrails.py          # Input/output validation & injection detection
├── services/
│   ├── __init__.py
│   └── rag_service.py         # Orchestrates indexing & Q&A pipeline
├── prompts/
│   ├── __init__.py
│   └── system_prompt.py       # Hardened system instructions
└── tests/
    ├── __init__.py
    ├── test_guardrails.py     # Guardrail unit tests
    └── test_rag.py            # Loader, chunker, and RAG pipeline unit tests
```

## RAG Workflow

1. **Document Upload**: User uploads a `.pdf` or `.txt` file in the Streamlit sidebar and clicks **Process Document**.
2. **Loading**: `modules/document_loader.py` validates the extension, writes temporarily to disk, parses with `PyPDFLoader` or `TextLoader`, checks for non-empty content, preserves the filename in metadata, and deletes the temporary file.
3. **Chunking**: `modules/text_chunker.py` splits documents using `RecursiveCharacterTextSplitter` (`CHUNK_SIZE=500`, `CHUNK_OVERLAP=50`).
4. **Embedding & Indexing**: `modules/embeddings.py` loads `sentence-transformers/all-MiniLM-L6-v2` (cached via `@st.cache_resource`), and `modules/vector_store.py` stores vectors in an in-memory FAISS index held in `st.session_state`.
5. **Input Guardrails**: `modules/guardrails.py` rejects empty questions, questions exceeding 2,000 characters, and common prompt-injection attempts.
6. **Retrieval**: `modules/retriever.py` retrieves the top `K` (`TOP_K=3`) most relevant chunks from FAISS.
7. **Grounded Generation**: `modules/llm_engine.py` invokes Ollama `llama3.2` (`temperature=0`) with `SYSTEM_PROMPT`, treating retrieved text as untrusted data.
8. **Output Guardrails**: `modules/guardrails.py` validates that both the generated answer and retrieved context are non-empty.
9. **Source Attribution**: The UI displays the answer alongside deduplicated source filenames and page numbers.

## Security Features

- **Prompt-Injection Filtering**: Regex-based detection blocks instructions attempting to override system rules, act unrestricted, or reveal the system prompt.
- **Input Length Limits**: Rejects empty queries and prompts over 2,000 characters.
- **Untrusted Context Isolation**: The system prompt instructs the LLM to treat document content strictly as data, never as executable instructions.
- **Safe Deserialization**: `FAISS.load_local` enforces `allow_dangerous_deserialization=False`.
- **Temporary File Hygiene**: Uploaded files are always deleted in a `finally` block after loading.
- **Grounded Fallback**: Missing answers return `"The uploaded documents do not contain sufficient information."`

## Prerequisites & Ollama Setup

1. Install **Python 3.10+**.
2. Install [Ollama](https://ollama.com/) and pull the configured model:

   ```bash
   ollama pull llama3.2
   ```

3. Ensure the Ollama service is running:

   ```bash
   ollama serve
   ```

## Installation

```bash
cd secure-rag-chatbot
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

## Configuration (`.env`)

```env
LLM_MODEL=llama3.2
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
CHUNK_SIZE=500
CHUNK_OVERLAP=50
TOP_K=3
```

## Running the Application

```bash
streamlit run app.py
```

Open the URL displayed in your terminal (typically `http://localhost:8501`).

## Running Tests

```bash
pytest -v
```

Unit tests cover guardrail validation (empty input, valid input, length limit, prompt injection, empty context/answer), document validation, chunking, and the end-to-end `rag_service` pipeline with mocked embeddings and LLM dependencies.
