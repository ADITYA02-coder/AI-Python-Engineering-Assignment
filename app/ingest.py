from pathlib import Path
import re

import fitz


PDF_DIR = Path("data/pdfs")


def clean_text(text: str) -> str:
    """
    Clean extracted PDF text while preserving meaningful content.
    """

    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def extract_printed_page_number(text: str, fallback: int) -> int:
    """
    Extract the printed page number from the PDF text.

    Example:
        Copyright...
        Page 683

    If no printed page number is found, use the PDF page index.
    """

    match = re.search(
        r"\bPage\s+(\d+)\b",
        text,
        flags=re.IGNORECASE,
    )

    if match:
        return int(match.group(1))

    return fallback


def extract_pages():
    """
    Extract text from every PDF page while preserving
    both PDF page index and printed page number.
    """

    documents = []

    pdf_files = sorted(PDF_DIR.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in {PDF_DIR.resolve()}"
        )

    for pdf_path in pdf_files:
        print(f"Processing: {pdf_path.name}")

        doc = fitz.open(pdf_path)

        for pdf_page_number, page in enumerate(doc, start=1):

            raw_text = page.get_text("text")

            if not raw_text.strip():
                continue

            printed_page_number = extract_printed_page_number(
                raw_text,
                pdf_page_number,
            )

            text = clean_text(raw_text)

            if not text:
                continue

            documents.append(
                {
                    "document_name": pdf_path.name,
                    "pdf_page_number": pdf_page_number,
                    "printed_page_number": printed_page_number,
                    "text": text,
                }
            )

        doc.close()

    return documents


def chunk_text(
    text: str,
    chunk_size: int = 800,
    overlap: int = 150,
):
    """
    Split text into overlapping chunks.
    """

    if not text:
        return []

    chunks = []
    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = end - overlap

    return chunks


def create_chunks(pages):
    """
    Create chunks while preserving complete citation metadata.
    """

    chunks = []

    for page in pages:

        page_chunks = chunk_text(page["text"])

        for chunk_index, text in enumerate(page_chunks):

            chunks.append(
                {
                    "document_name": page["document_name"],
                    "pdf_page_number": page["pdf_page_number"],
                    "printed_page_number": page["printed_page_number"],
                    "chunk_index": chunk_index,
                    "text": text,
                }
            )

    return chunks


if __name__ == "__main__":

    pages = extract_pages()

    print(f"\nTotal pages extracted: {len(pages)}")

    chunks = create_chunks(pages)

    print(f"Total chunks created: {len(chunks)}")

    for chunk in chunks[:3]:

        print("\n" + "=" * 60)
        print(f"Document: {chunk['document_name']}")
        print(f"PDF Page: {chunk['pdf_page_number']}")
        print(f"Printed Page: {chunk['printed_page_number']}")
        print(f"Chunk: {chunk['chunk_index']}")
        print(f"Text: {chunk['text'][:500]}")