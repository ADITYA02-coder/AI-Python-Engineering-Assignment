from sentence_transformers import SentenceTransformer

from app.config import (
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    RETRIEVAL_SCORE_THRESHOLD,
    RETRIEVAL_TOP_K,
)

from app.vector_store import get_qdrant_client


# -------------------------------------------------
# Load embedding model ONCE
# -------------------------------------------------

_embedding_model = None


def get_embedding_model():
    """
    Load the embedding model once and reuse it.
    """

    global _embedding_model

    if _embedding_model is None:
        print(
            f"Loading embedding model: {EMBEDDING_MODEL}"
        )

        _embedding_model = SentenceTransformer(
            EMBEDDING_MODEL
        )

        print("Embedding model loaded.")

    return _embedding_model


# -------------------------------------------------
# Retrieve Documents
# -------------------------------------------------

def retrieve_documents(
    query: str,
    top_k: int = RETRIEVAL_TOP_K,
    score_threshold: float = RETRIEVAL_SCORE_THRESHOLD,
):
    """
    Retrieve relevant document chunks from Qdrant.
    """

    model = get_embedding_model()

    query_embedding = model.encode(
        query,
        normalize_embeddings=True,
    ).tolist()

    client = get_qdrant_client()

    try:

        results = client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_embedding,
            limit=top_k,
            with_payload=True,
        ).points

        filtered_results = [
            result
            for result in results
            if result.score >= score_threshold
        ]

        return filtered_results

    finally:

        client.close()


# -------------------------------------------------
# Build LLM Context
# -------------------------------------------------

def build_context(results):
    """
    Convert retrieved chunks into context for the LLM.
    """

    context_parts = []

    for index, result in enumerate(
        results,
        start=1,
    ):

        payload = result.payload

        context_parts.append(
            f"""
SOURCE {index}

Document:
{payload['document_name']}

PDF Page:
{payload['pdf_page_number']}

Printed Page:
{payload['printed_page_number']}

Chunk:
{payload['chunk_index']}

Similarity Score:
{result.score:.4f}

Text:
{payload['text']}
"""
        )

    return "\n".join(context_parts)


# -------------------------------------------------
# Display Sources
# -------------------------------------------------

def display_sources(results):
    """
    Display the exact sources used to answer the question.
    """

    print("\n" + "=" * 80)
    print("SOURCES")
    print("=" * 80)

    for index, result in enumerate(
        results,
        start=1,
    ):

        payload = result.payload

        print(
            f"\n[{index}] "
            f"{payload['document_name']}"
        )

        print(
            f"    Printed Page: "
            f"{payload['printed_page_number']}"
        )

        print(
            f"    PDF Page: "
            f"{payload['pdf_page_number']}"
        )

        print(
            f"    Chunk: "
            f"{payload['chunk_index']}"
        )

        print(
            f"    Similarity Score: "
            f"{result.score:.4f}"
        )


# -------------------------------------------------
# CLI Test
# -------------------------------------------------

def main():

    question = input(
        "\nAsk a legal question: "
    ).strip()

    if not question:

        print("Please enter a question.")

        return

    print("\nSearching legal documents...")

    results = retrieve_documents(question)

    if not results:

        print(
            "\nI'm sorry, but this information "
            "is not available in the supplied documents."
        )

        return

    print(
        f"Found {len(results)} relevant sources."
    )

    context = build_context(results)

    print("\nRetrieved context successfully.")

    display_sources(results)


if __name__ == "__main__":
    main()