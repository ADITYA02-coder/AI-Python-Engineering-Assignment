# Legal Document RAG Assistant

A Retrieval-Augmented Generation (RAG) application that answers questions using only the supplied Supreme Court legal documents. The system retrieves relevant document chunks and generates grounded answers with source information.

## Architecture

```text
PDF Documents
     ↓
PyMuPDF Text Extraction
     ↓
Text Cleaning & Chunking
     ↓
Sentence Transformer Embeddings
     ↓
Qdrant Vector Database
     ↓
Semantic Retrieval
     ↓
Retrieved Legal Context
     ↓
OpenRouter LLM
     ↓
Grounded Answer + Sources
     ↓
Streamlit UI
```

## Libraries & Technologies

* **Python** — Core application
* **Streamlit** — Web interface
* **PyMuPDF (fitz)** — PDF text extraction
* **Sentence Transformers** — Text embeddings
* **Qdrant** — Local vector database and similarity search
* **OpenRouter API** — LLM-based answer generation
* **Requests** — API communication
* **python-dotenv** — Environment variable management
* **PyTorch / Torchvision** — ML dependencies

## Embedding Model

**`sentence-transformers/all-MiniLM-L6-v2`**

The model converts document chunks and user questions into **384-dimensional embeddings**. Qdrant uses cosine similarity to retrieve the most relevant chunks.

## Assumptions

* Answers must be based only on the supplied legal PDF documents.
* The supplied PDFs contain extractable text.
* Retrieved context is sufficient for the LLM to generate a grounded answer.
* If relevant information cannot be found in the supplied documents, the system should not generate an unsupported answer.
* The OpenRouter API key is stored locally in `.env` and is not committed to GitHub.

## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/ADITYA02-coder/AI-Python-Engineering-Assignment.git
cd pdf-rag-assignment
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv
```

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file:

```env
OPENROUTER_API_KEY=your_api_key_here
```

### 5. Index the documents

```bash
python -m app.vector_store
```

### 6. Run the application

```bash
python -m streamlit run app/main.py
```

Open the displayed local URL in your browser.

**Note:** `.env`, the virtual environment, and generated local vector-storage files should remain excluded through `.gitignore`.
