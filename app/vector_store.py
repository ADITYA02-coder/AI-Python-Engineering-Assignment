from sentence_transformers import SentenceTransformer

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    PointStruct,
    VectorParams,
)

from app.config import (
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    QDRANT_PATH,
    VECTOR_SIZE,
)


def get_embedding_model():
    """
    Load the local embedding model.
    """

    print(f"Loading embedding model: {EMBEDDING_MODEL}")

    model = SentenceTransformer(EMBEDDING_MODEL)

    print("Embedding model loaded.")

    return model


def get_qdrant_client():
    """
    Create a local persistent Qdrant client.
    """

    return QdrantClient(path=QDRANT_PATH)


def create_collection(client, recreate=False):
    """
    Create the Qdrant collection.

    If recreate=True, the existing collection is deleted
    and rebuilt from scratch.
    """

    collections = client.get_collections().collections

    existing_names = [
        collection.name
        for collection in collections
    ]

    if recreate and COLLECTION_NAME in existing_names:

        print(
            f"Deleting existing collection: "
            f"{COLLECTION_NAME}"
        )

        client.delete_collection(
            collection_name=COLLECTION_NAME
        )

    collections = client.get_collections().collections

    existing_names = [
        collection.name
        for collection in collections
    ]

    if COLLECTION_NAME not in existing_names:

        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(
                size=VECTOR_SIZE,
                distance=Distance.COSINE,
            ),
        )

        print(
            f"Created collection: "
            f"{COLLECTION_NAME}"
        )

    else:

        print(
            f"Collection already exists: "
            f"{COLLECTION_NAME}"
        )


def index_chunks(client, model, chunks):
    """
    Generate embeddings and store document chunks in Qdrant.
    """

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    print(
        f"Generating embeddings for "
        f"{len(texts)} chunks..."
    )

    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
    )

    print("Embeddings generated.")

    points = []

    for index, (chunk, embedding) in enumerate(
        zip(chunks, embeddings)
    ):

        point = PointStruct(
            id=index,

            vector=embedding.tolist(),

            payload={
                "document_name": chunk["document_name"],

                "pdf_page_number": (
                    chunk["pdf_page_number"]
                ),

                "printed_page_number": (
                    chunk["printed_page_number"]
                ),

                "chunk_index": (
                    chunk["chunk_index"]
                ),

                "text": chunk["text"],
            },
        )

        points.append(point)

    print(
        f"Uploading {len(points)} points to Qdrant..."
    )

    client.upsert(
        collection_name=COLLECTION_NAME,
        points=points,
    )

    print("Documents successfully indexed.")


def main():

    from app.ingest import (
        create_chunks,
        extract_pages,
    )

    pages = extract_pages()

    chunks = create_chunks(pages)

    print(f"Pages: {len(pages)}")
    print(f"Chunks: {len(chunks)}")

    model = get_embedding_model()

    client = get_qdrant_client()

    try:

        # Recreate because our payload structure changed.
        create_collection(
            client,
            recreate=True,
        )

        index_chunks(
            client,
            model,
            chunks,
        )

        collection_info = client.get_collection(
            COLLECTION_NAME
        )

        print("\nQdrant collection information:")

        print(
            f"Vectors stored: "
            f"{collection_info.points_count}"
        )

    finally:

        client.close()

        print("Qdrant client closed.")


if __name__ == "__main__":
    main()