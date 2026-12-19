
import fitz
from pathlib import Path


def load_pdf(file_path: str):
    documents = []

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"PDF not found: {file_path}")

    pdf = fitz.open(path)

    try:
        if pdf.is_encrypted:
            raise ValueError("Encrypted PDFs are not supported")

        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text")

            if not text.strip():
                continue

            documents.append({
                "text": text,
                "metadata": {
                    "source": path.name,
                    "page": page_number,
                    "file_type": "pdf"
                }
            })

    finally:
        pdf.close()

    return documents
