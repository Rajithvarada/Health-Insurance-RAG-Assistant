from pathlib import Path
import hashlib
import re

import chromadb
from pypdf import PdfReader

PROJECT_DIR = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT_DIR / "data" / "chroma_db"
DOCUMENTS_DIR = PROJECT_DIR / "documents"

COLLECTION_NAME = "insurance_policies"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150


def clean_text(text):
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def split_into_chunks(text):
    chunks = []
    start = 0

    while start < len(text):
        end = start + CHUNK_SIZE
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = end - CHUNK_OVERLAP

    return chunks


def process_pdf(pdf_path):
    print(f"\nProcessing PDF: {pdf_path.name}")

    reader = PdfReader(str(pdf_path))

    documents = []
    metadatas = []
    ids = []

    for page_number, page in enumerate(reader.pages, start=1):
        extracted_text = page.extract_text() or ""
        extracted_text = clean_text(extracted_text)

        if not extracted_text:
            continue

        chunks = split_into_chunks(extracted_text)

        for chunk_number, chunk in enumerate(chunks, start=1):
            unique_text = (
                f"{pdf_path.name}_{page_number}_{chunk_number}_{chunk}"
            )

            chunk_id = hashlib.sha256(
                unique_text.encode("utf-8")
            ).hexdigest()

            documents.append(chunk)
            metadatas.append({
                "source": pdf_path.name,
                "page": page_number,
                "chunk": chunk_number
            })
            ids.append(chunk_id)

    if not documents:
        print("No extractable text found in this PDF.")
        return 0

    client = chromadb.PersistentClient(path=str(DB_PATH))
    collection = client.get_collection(COLLECTION_NAME)

    collection.add(
        documents=documents,
        metadatas=metadatas,
        ids=ids
    )

    print(f"Pages processed: {len(reader.pages)}")
    print(f"Chunks created: {len(documents)}")
    print("PDF content saved to ChromaDB.")

    return len(documents)


def main():
    print("=" * 55)
    print("HEALTH INSURANCE RAG - PDF INGESTION")
    print("=" * 55)

    pdf_files = list(DOCUMENTS_DIR.glob("*.pdf"))

    if not pdf_files:
        print("\nNo PDF files found.")
        print(f"Place a PDF inside: {DOCUMENTS_DIR}")
        return

    total_chunks = 0

    for pdf_path in pdf_files:
        try:
            total_chunks += process_pdf(pdf_path)
        except Exception as error:
            print(f"Error processing {pdf_path.name}: {error}")

    print("\n" + "=" * 55)
    print(f"Total new chunks processed: {total_chunks}")

    client = chromadb.PersistentClient(path=str(DB_PATH))
    collection = client.get_collection(COLLECTION_NAME)
    print(f"Total documents in database: {collection.count()}")
    print("=" * 55)


if __name__ == "__main__":
    main()
