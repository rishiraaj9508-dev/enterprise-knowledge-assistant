
from pathlib import Path

from docx import Document as DocxDocument

from app.ingestion.loader import load_pdf


def parse_document(file_path: str):
    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"File not found: {file_path}")

    extension = path.suffix.lower()

    # PDF parsing
    if extension == ".pdf":
        return load_pdf(str(path))

    # TXT parsing
    elif extension == ".txt":
        text = path.read_text(encoding="utf-8")

        if not text.strip():
            return []

        return [{
            "text": text,
            "metadata": {
                "source": path.name,
                "page": None,
                "file_type": "txt"
            }
        }]

    # DOCX parsing
    elif extension == ".docx":
        doc = DocxDocument(str(path))

        documents = []

        for index, paragraph in enumerate(doc.paragraphs):
            text = paragraph.text.strip()

            if not text:
                continue

            documents.append({
                "text": text,
                "metadata": {
                    "source": path.name,
                    "paragraph": index,
                    "file_type": "docx"
                }
            })

        return documents

    else:
        raise ValueError(
            f"Unsupported file format: {extension}"
        )
