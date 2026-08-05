# Legal Document RAG Assistant

A Retrieval-Augmented Generation (RAG) application that answers questions using only information retrieved from the supplied legal PDF documents.

## Architecture

```text
PDF Documents
      ↓
PyMuPDF Text Extraction
      ↓
Text Cleaning & Chunking
      ↓
Sentence Transformers
(all-MiniLM-L6-v2)
      ↓
Qdrant Vector Database
      ↓
User Question
      ↓
Query Embedding
      ↓
Similarity Search
      ↓
Retrieved Document Chunks
      ↓
OpenRouter Free LLM
      ↓
Grounded Answer + Sources
```

## Technologies

* Python 3.11+
* Streamlit — web interface
* PyMuPDF — PDF text extraction
* Sentence Transformers — text embeddings
* Qdrant — local vector database
* OpenRouter — LLM API
* Requests — API communication
* python-dotenv — environment configuration

## Embedding Model

`sentence-transformers/all-MiniLM-L6-v2`

The model generates 384-dimensional embeddings, which are stored in the Qdrant `legal_documents` collection using cosine similarity.

## Key Features

* Processes all supplied PDF documents.
* Splits extracted text into overlapping chunks.
* Generates vector embeddings.
* Stores and retrieves chunks using Qdrant.
* Generates answers using an OpenRouter free model.
* Displays document name, PDF page, printed page, similarity score, and retrieved text.
* Restricts generated answers to retrieved document context.
* Clearly reports when information is unavailable in the supplied documents.

## Assumptions

* The supplied PDFs contain machine-readable text.
* Qdrant is used locally through persistent storage.
* The application is intended to answer questions based only on the supplied documents.
* The OpenRouter API key is provided through an environment variable.

## Setup

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd pdf-rag-assignment

python -m venv venv
```

### Windows

```powershell
venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a `.env` file:

```env
OPENROUTER_API_KEY=your_api_key_here
```

Index the documents:

```bash
python -m app.vector_store
```

Run the application:

```bash
python -m streamlit run app/main.py
```

Open:

```text
http://localhost:8501
```

## Citation & Grounding

Each response displays the retrieved source documents, page information, similarity score, and the exact retrieved text used as context. If the required information cannot be found in the supplied documents, the application reports that the information is unavailable rather than fabricating an answer.
