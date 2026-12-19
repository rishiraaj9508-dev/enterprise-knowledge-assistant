
from app.ingestion.parser import parse_document
from app.ingestion.chunker import chunk_documents


def ingest_document(file_path: str):
    # Step 1: Extract text and metadata
    parsed_documents = parse_document(file_path)

    if not parsed_documents:
        raise ValueError("No extractable text found in document")

    # Step 2: Generate chunks
    chunks = chunk_documents(
        parsed_documents,
        chunk_size=1000,
        chunk_overlap=150
    )

    if not chunks:
        raise ValueError("No chunks generated")

    # Step 3: Return ingestion result
    return {
        "source": file_path,
        "total_pages_or_sections": len(parsed_documents),
        "total_chunks": len(chunks),
        "chunks": chunks
    }
