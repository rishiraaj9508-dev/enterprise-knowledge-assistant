from pathlib import Path
from pypdf import PdfReader


def load_pdf(file_path: str):
    """Extract text page-by-page from a PDF file using pypdf (or PyMuPDF if available)."""
    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"PDF not found: {file_path}")

    documents = []

    try:
        import fitz  # type: ignore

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
                        "file_type": "pdf",
                    },
                })
        finally:
            pdf.close()
        return documents
    except ImportError:
        pass

    reader = PdfReader(str(path))
    if reader.is_encrypted:
        raise ValueError("Encrypted PDFs are not supported")

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if not text.strip():
            continue
        documents.append({
            "text": text,
            "metadata": {
                "source": path.name,
                "page": page_number,
                "file_type": "pdf",
            },
        })

    return documents
