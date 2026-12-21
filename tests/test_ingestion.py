from pathlib import Path

import pytest

from app.ingestion.chunker import chunk_documents
from app.ingestion.parser import parse_document
from app.ingestion.pipeline import ingest_document


def test_chunk_documents_validates_params():
    with pytest.raises(ValueError):
        chunk_documents([], chunk_size=0)
    with pytest.raises(ValueError):
        chunk_documents([], chunk_size=100, chunk_overlap=100)


def test_ingest_txt_document(tmp_path: Path):
    sample = tmp_path / "policy.txt"
    sample.write_text("Enterprise security policy requires MFA for all employees. " * 30, encoding="utf-8")

    parsed = parse_document(str(sample))
    assert len(parsed) == 1
    assert parsed[0]["metadata"]["file_type"] == "txt"

    result = ingest_document(str(sample))
    assert result["total_pages_or_sections"] == 1
    assert result["total_chunks"] >= 2
    assert result["chunks"][0]["metadata"]["chunk_index"] == 0
