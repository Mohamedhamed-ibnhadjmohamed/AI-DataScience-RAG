# AI & Data Science Assistant (RAG)

## Description

AI & Data Science Assistant is an intelligent documentary assistant based on Retrieval-Augmented Generation (RAG). The project aims to help students explore and understand key topics by asking natural-language questions over a curated document knowledge base.

The assistant is planned to support questions in the following domains:

- Machine Learning
- Deep Learning
- Natural Language Processing (NLP)
- Data Science

## Main Objectives

- Provide a clear and reliable question-answering experience grounded in source documents.
- Build a modular RAG pipeline that can be extended and evaluated over time.
- Offer a simple Streamlit interface for interacting with the assistant.
- Keep the codebase maintainable, testable, and easy to configure.

## Technologies Used

- **Python** — core programming language
- **Streamlit** — web application interface
- **PyMuPDF** — PDF text extraction
- **LangChain Text Splitters** — document chunking utilities
- **Ollama** — local model runtime
- **nomic-embed-text** — embedding model (via Ollama)
- **Qwen3** — large language model for answer generation (via Ollama)
- **ChromaDB** — vector database for similarity search
- **python-dotenv** — environment variable management

## Planned RAG Architecture

The planned pipeline will follow these stages (to be implemented in upcoming sprints):

1. **Document ingestion** — load PDF documents from the `data/` directory.
2. **Text extraction** — extract text content using PyMuPDF.
3. **Chunking** — split text into overlapping chunks using LangChain text splitters.
4. **Embedding** — generate vector embeddings with `nomic-embed-text` through Ollama.
5. **Indexing** — store embeddings and metadata in ChromaDB.
6. **Retrieval** — retrieve the most relevant chunks for a user question.
7. **Generation** — generate a grounded answer using `qwen3` through Ollama.
8. **Evaluation** — measure retrieval and answer quality using scripts in `evaluation/`.

> **Status:** Project structure initialized. The RAG pipeline and application features are not implemented yet.

## Project Structure

```text
AI-DataScience-RAG/
│
├── app.py                  # Streamlit application entry point
├── requirements.txt        # Python dependencies
├── .env.example            # Example environment configuration
├── .gitignore              # Git ignore rules
├── README.md               # Project documentation
│
├── data/                   # Source documents (PDFs)
├── database/               # Local vector database storage (generated)
├── screenshots/            # Application screenshots
├── tests/                  # Automated tests
├── evaluation/             # Evaluation scripts and reports
│
└── src/                    # Application source code
    └── __init__.py
```

## Installation

> To be completed as development progresses.

Planned steps (Windows):

```powershell
# 1. Create and activate a virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment variables
# Copy .env.example to .env and adjust values if needed
copy .env.example .env
```

**Prerequisites (planned):**

- Python 3.10+ installed
- [Ollama](https://ollama.com/) installed and running locally
- Required Ollama models pulled (e.g., `qwen3:1.7b`, `nomic-embed-text`)

## Execution

> To be completed later.

The application entry point will be:

```powershell
streamlit run app.py
```

## License

To be defined.
