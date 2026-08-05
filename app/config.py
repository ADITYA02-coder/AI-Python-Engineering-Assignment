import os

from dotenv import load_dotenv


load_dotenv()


OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

if not OPENROUTER_API_KEY:
    raise ValueError(
        "OPENROUTER_API_KEY is missing. "
        "Please add it to your .env file."
    )


EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

QDRANT_PATH = "qdrant_storage"

COLLECTION_NAME = "legal_documents"

VECTOR_SIZE = 384

RETRIEVAL_TOP_K = 5

RETRIEVAL_SCORE_THRESHOLD = 0.50