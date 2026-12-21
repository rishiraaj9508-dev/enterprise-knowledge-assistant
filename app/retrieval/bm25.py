from __future__ import annotations

import re
from rank_bm25 import BM25Okapi


_TOKEN_RE = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class BM25Index:
    """In-memory BM25 lexical index built over chunk metadata."""

    def __init__(self, chunks: list[dict] | None = None):
        self.chunks: list[dict] = []
        self._bm25: BM25Okapi | None = None
        if chunks:
            self.build(chunks)

    def build(self, chunks: list[dict]) -> None:
        self.chunks = list(chunks)
        if not self.chunks:
            self._bm25 = None
            return
        tokenized_corpus = [tokenize(c["text"]) for c in self.chunks]
        self._bm25 = BM25Okapi(tokenized_corpus)

    def search(
        self,
        query: str,
        top_k: int = 5,
        document_ids: list[int] | None = None,
    ) -> list[dict]:
        if not query.strip() or top_k <= 0 or self._bm25 is None or not self.chunks:
            return []

        tokens = tokenize(query)
        if not tokens:
            return []

        scores = self._bm25.get_scores(tokens)
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: float(scores[i]),
            reverse=True,
        )

        allowed_ids = set(document_ids) if document_ids else None
        results: list[dict] = []

        for idx in ranked_indices:
            score = float(scores[idx])
            if score <= 0.0:
                break
            chunk = self.chunks[idx]
            doc_id = chunk.get("metadata", {}).get("document_id")
            if allowed_ids is not None and doc_id not in allowed_ids:
                continue
            results.append({
                "chunk_id": chunk["chunk_id"],
                "text": chunk["text"],
                "metadata": chunk.get("metadata", {}),
                "score": score,
            })
            if len(results) >= top_k:
                break

        return results
