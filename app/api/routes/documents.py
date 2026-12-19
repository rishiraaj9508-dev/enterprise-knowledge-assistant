import uuid
import io
import zipfile
from pathlib import Path

from fastapi import (
    APIRouter,
    File,
    UploadFile,
    Depends,
    HTTPException
)
from fastapi.responses import FileResponse, StreamingResponse
from sqlalchemy.orm import Session

from app.database.session import get_db
from app.database.models import Document


router = APIRouter(
    prefix="/documents",
    tags=["Documents"]
)

UPLOAD_DIR = Path("data/raw")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

MAX_FILE_SIZE = 10 * 1024 * 1024


# =====================================================
# 1. UPLOAD DOCUMENT
# POST /api/v1/documents/upload
# Uploads a PDF, saves it on disk and stores its metadata in PostgreSQL.
# =====================================================

@router.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    extension = Path(file.filename or "").suffix.lower()

    if extension != ".pdf":
        raise HTTPException(400, "Only PDF files are allowed")

    content = await file.read(MAX_FILE_SIZE + 1)

    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(413, "File exceeds 10 MB limit")

    if not content.startswith(b"%PDF-"):
        raise HTTPException(400, "Invalid PDF file")

    document_id = str(uuid.uuid4())
    file_path = UPLOAD_DIR / f"{document_id}.pdf"

    try:
        file_path.write_bytes(content)

        document = Document(
            filename=Path(file.filename or "document.pdf").name,
            file_path=str(file_path),
            status="uploaded"
        )

        db.add(document)
        db.commit()
        db.refresh(document)

        return {
            "id": document.id,
            "filename": document.filename,
            "status": document.status,
            "created_at": document.created_at
        }

    except Exception:
        db.rollback()
        file_path.unlink(missing_ok=True)
        raise HTTPException(500, "Document upload failed")


# =====================================================
# 2. LIST ALL DOCUMENTS
# GET /api/v1/documents
# Returns metadata of all uploaded documents in JSON format.
# =====================================================

@router.get("/")
def list_documents(
    db: Session = Depends(get_db)
):
    documents = db.query(Document).all()

    return {
        "total": len(documents),
        "documents": [
            {
                "id": doc.id,
                "filename": doc.filename,
                "status": doc.status,
                "created_at": doc.created_at
            }
            for doc in documents
        ]
    }


# =====================================================
# 3. GET SINGLE DOCUMENT
# GET /api/v1/documents/{document_id}
# Returns metadata of one document using its database ID.
# =====================================================

@router.get("/{document_id}")
def get_document(
    document_id: int,
    db: Session = Depends(get_db)
):
    document = db.query(Document).filter(
        Document.id == document_id
    ).first()

    if not document:
        raise HTTPException(404, "Document not found")

    return {
        "id": document.id,
        "filename": document.filename,
        "file_path": document.file_path,
        "status": document.status,
        "created_at": document.created_at
    }


# =====================================================
# 4. DOWNLOAD SINGLE DOCUMENT
# GET /api/v1/documents/{document_id}/download
# Downloads the physical PDF file associated with a document.
# =====================================================

@router.get("/{document_id}/download")
def download_document(
    document_id: int,
    db: Session = Depends(get_db)
):
    document = db.query(Document).filter(
        Document.id == document_id
    ).first()

    if not document:
        raise HTTPException(404, "Document not found")

    file_path = Path(document.file_path)

    if not file_path.is_file():
        raise HTTPException(404, "Physical file not found")

    return FileResponse(
        path=file_path,
        filename=document.filename,
        media_type="application/pdf"
    )


# =====================================================
# 5. DOWNLOAD ALL DOCUMENTS
# GET /api/v1/documents/download_all
# Downloads all available PDF files together in a ZIP archive.
# =====================================================

@router.get("/download_all")
def download_all_documents(
    db: Session = Depends(get_db)
):
    documents = db.query(Document).all()

    if not documents:
        raise HTTPException(404, "No documents found")

    zip_buffer = io.BytesIO()
    added_files = 0

    with zipfile.ZipFile(
        zip_buffer,
        mode="w",
        compression=zipfile.ZIP_DEFLATED
    ) as zip_file:

        for document in documents:
            if not document.file_path:
                continue

            file_path = Path(document.file_path)

            if not file_path.is_file():
                continue

            zip_file.write(
                file_path,
                arcname=document.filename
            )

            added_files += 1

    if added_files == 0:
        raise HTTPException(404, "No available files to download")

    zip_buffer.seek(0)

    return StreamingResponse(
        zip_buffer,
        media_type="application/zip",
        headers={
            "Content-Disposition":
                "attachment; filename=documents.zip"
        }
    )


# =====================================================
# 6. DELETE DOCUMENT
# DELETE /api/v1/documents/{document_id}
# Deletes the document's database record and its physical PDF file.
# =====================================================

@router.delete("/{document_id}")
def delete_document(
    document_id: int,
    db: Session = Depends(get_db)
):
    document = db.query(Document).filter(
        Document.id == document_id
    ).first()

    if not document:
        raise HTTPException(404, "Document not found")

    file_path = Path(document.file_path)

    db.delete(document)
    db.commit()

    if file_path.is_file():
        try:
            file_path.unlink()
        except OSError:
            raise HTTPException(
                500,
                "Database record deleted, but physical file deletion failed"
            )

    return {
        "message": "Document deleted successfully",
        "document_id": document_id
    }


# =====================================================
# 7. REPROCESS DOCUMENT
# POST /api/v1/documents/{document_id}/reprocess
# Resets a document's processing status so it can be processed again.
# =====================================================

@router.post("/{document_id}/reprocess")
def reprocess_document(
    document_id: int,
    db: Session = Depends(get_db)
):
    document = db.query(Document).filter(
        Document.id == document_id
    ).first()

    if not document:
        raise HTTPException(404, "Document not found")

    file_path = Path(document.file_path)

    if not file_path.is_file():
        raise HTTPException(404, "Physical file not found")

    document.status = "uploaded"

    db.commit()
    db.refresh(document)

    return {
        "message": "Document marked for reprocessing",
        "document_id": document.id,
        "status": document.status
    }


# =====================================================
# 8. GET DOCUMENT STATUS
# GET /api/v1/documents/{document_id}/status
# Returns the current processing status of a document.
# =====================================================

@router.get("/{document_id}/status")
def get_document_status(
    document_id: int,
    db: Session = Depends(get_db)
):
    document = db.query(Document).filter(
        Document.id == document_id
    ).first()

    if not document:
        raise HTTPException(404, "Document not found")

    return {
        "document_id": document.id,
        "filename": document.filename,
        "status": document.status
    }
