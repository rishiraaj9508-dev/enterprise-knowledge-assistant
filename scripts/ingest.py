
import sys
from pathlib import Path

# Find the project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Add project root to Python's module search path
sys.path.insert(0, str(PROJECT_ROOT))

from app.ingestion.pipeline import ingest_document


if __name__ == "__main__":
    pdf_path = "data/raw/your-file.pdf"

    result = ingest_document(pdf_path)

    print("Source:", result["source"])
    print("Pages/sections:", result["total_pages_or_sections"])
    print("Total chunks:", result["total_chunks"])
