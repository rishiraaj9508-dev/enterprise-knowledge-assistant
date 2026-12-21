from __future__ import annotations

import re


_WORD_RE = re.compile(r"\w+")


class Reranker:
    """Reranks retrieved passages using a CrossEncoder when available, with lexical fallback."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", use_cross_encoder: bool = True):
        self.model_name = model_name
        self.use_cross_encoder = use_cross_encoder
        self._cross_encoder = None
        self._cross_encoder_failed = False

    def _get_cross_encoder(self):
        if not self.use_cross_encoder or self._cross_encoder_failed:
            return None
        if self._cross_encoder is None:
            try:
                from sentence_transformers import CrossEncoder

                self._cross_encoder = CrossEncoder(self.model_name)
            except Exception:
                self._cross_encoder_failed = True
                return None
        return self._cross_encoder

    @staticmethod
    def _lexical_overlap_score(query: str, text: str) -> float:
        q_tokens = set(_WORD_RE.findall(query.lower()))
        if not q_tokens:
            return 0.0
        t_tokens = set(_WORD_RE.findall(text.lower()))
        return len(q_tokens & t_tokens) / len(q_tokens)

    def rerank(
        self,
        query: str,
        documents: list[dict],
        top_k: int | None = None,
    ) -> list[dict]:
        if not documents:
            return []

        cross_encoder = self._get_cross_encoder()
        reranked: list[dict] = []

        if cross_encoder is not None:
            pairs = [(query, doc["text"]) for doc in documents]
            scores = cross_encoder.predict(pairs)
            for doc, score in zip(documents, scores):
                item = dict(doc)
                item["rerank_score"] = float(score)
                item["score"] = float(score)
                reranked.append(item)
        else:
            for doc in documents:
                item = dict(doc)
                base_score = float(doc.get("score", 0.0))
                overlap = self._lexical_overlap_score(query, doc["text"])
                combined = 0.7 * overlap + 0.3 * base_score
                item["rerank_score"] = combined
                item["score"] = combined
                reranked.append(item)

        reranked.sort(key=lambda x: x["rerank_score"], reverse=True)
        if top_k is not None:
            return reranked[:top_k]
        return reranked
