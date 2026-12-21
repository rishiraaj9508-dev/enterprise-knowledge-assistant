from __future__ import annotations

from sqlalchemy.orm import Session

from app.database.models import Conversation, Document, Feedback, Message


class DocumentRepository:
    """Data access helpers for Document records."""

    def __init__(self, db: Session):
        self.db = db

    def get(self, document_id: int) -> Document | None:
        return self.db.query(Document).filter(Document.id == document_id).first()

    def list_all(self) -> list[Document]:
        return self.db.query(Document).order_by(Document.created_at.desc()).all()

    def create(self, filename: str, file_path: str, status: str = "uploaded") -> Document:
        doc = Document(filename=filename, file_path=file_path, status=status)
        self.db.add(doc)
        self.db.commit()
        self.db.refresh(doc)
        return doc

    def update_status(
        self,
        document: Document,
        status: str,
        chunk_count: int | None = None,
        error_message: str | None = None,
    ) -> Document:
        document.status = status
        if chunk_count is not None:
            document.chunk_count = chunk_count
        document.error_message = error_message
        self.db.commit()
        self.db.refresh(document)
        return document

    def delete(self, document: Document) -> None:
        self.db.delete(document)
        self.db.commit()


class ChatRepository:
    """Data access helpers for Conversation, Message, and Feedback records."""

    def __init__(self, db: Session):
        self.db = db

    def get_conversation(self, conversation_id: str) -> Conversation | None:
        return (
            self.db.query(Conversation)
            .filter(Conversation.id == conversation_id)
            .first()
        )

    def create_conversation(self, title: str = "New Conversation", conversation_id: str | None = None) -> Conversation:
        conv = Conversation(title=title[:255])
        if conversation_id:
            conv.id = conversation_id
        self.db.add(conv)
        self.db.commit()
        self.db.refresh(conv)
        return conv

    def list_conversations(self) -> list[Conversation]:
        return (
            self.db.query(Conversation)
            .order_by(Conversation.updated_at.desc())
            .all()
        )

    def delete_conversation(self, conversation: Conversation) -> None:
        self.db.delete(conversation)
        self.db.commit()

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        sources: list | None = None,
    ) -> Message:
        msg = Message(
            conversation_id=conversation_id,
            role=role,
            content=content,
            sources=sources,
        )
        self.db.add(msg)
        self.db.commit()
        self.db.refresh(msg)
        return msg

    def get_messages(self, conversation_id: str) -> list[Message]:
        return (
            self.db.query(Message)
            .filter(Message.conversation_id == conversation_id)
            .order_by(Message.created_at.asc(), Message.id.asc())
            .all()
        )

    def add_feedback(
        self,
        conversation_id: str,
        rating: int,
        message_id: int | None = None,
        comment: str | None = None,
    ) -> Feedback:
        fb = Feedback(
            conversation_id=conversation_id,
            message_id=message_id,
            rating=rating,
            comment=comment,
        )
        self.db.add(fb)
        self.db.commit()
        self.db.refresh(fb)
        return fb
