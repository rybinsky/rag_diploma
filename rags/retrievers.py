import re
from typing import Any, Callable, Dict, List, Optional

import numpy as np
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from rags.utils import setup_logging

from .vector_stores import BaseVectorStore

logger = setup_logging("retrievers")


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def mmr_reranker(docs: List[Document], query: str, lambda_param: float = 0.5) -> List[Document]:
    if not docs or "embedding" not in docs[0].metadata:
        return docs

    doc_embs = np.array([doc.metadata["embedding"] for doc in docs])
    query_emb = np.array(docs[0].metadata.get("embedding_func", lambda q: np.zeros(doc_embs.shape[1]))(query))

    selected = []
    candidate_idx = list(range(len(docs)))

    while candidate_idx and len(selected) < len(docs):
        if not selected:
            scores = doc_embs @ query_emb / (np.linalg.norm(doc_embs, axis=1) * np.linalg.norm(query_emb) + 1e-9)
            best_idx = int(np.argmax(scores))
        else:
            scores = []
            for i in candidate_idx:
                sim_to_query = np.dot(query_emb, doc_embs[i]) / (
                    np.linalg.norm(query_emb) * np.linalg.norm(doc_embs[i]) + 1e-9
                )
                sim_to_selected = max(
                    [
                        np.dot(doc_embs[i], doc_embs[j])
                        / (np.linalg.norm(doc_embs[i]) * np.linalg.norm(doc_embs[j]) + 1e-9)
                        for j in selected
                    ]
                )
                score = lambda_param * sim_to_query - (1 - lambda_param) * sim_to_selected
                scores.append(score)
            best_idx = candidate_idx[np.argmax(scores)]

        selected.append(best_idx)
        candidate_idx.remove(best_idx)

    return [docs[i] for i in selected]


class HybridRetriever:
    def __init__(
        self,
        *,
        vector_store: Optional[BaseVectorStore] = None,
        k: int = 5,
        bm25_corpus: Optional[List[Document]] = None,
        dense_weight: float = 0.1,
        sparse_weight: float = 15.1,
        reranker: Optional[Callable[[List[Document], str], List[Document]]] = None,
        parent_mapping: Optional[Dict[str, Document]] = None,
    ) -> None:
        super().__init__()
        self.vector_store = vector_store
        self.k = k
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight
        self.reranker = reranker
        self.parent_mapping = parent_mapping

        # BM25 init
        if bm25_corpus:
            tokenized = [doc.page_content.split() for doc in bm25_corpus]
            self.bm25 = BM25Okapi(tokenized)
            self.bm25_docs = bm25_corpus
            self.bm25_enabled = True
        else:
            self.bm25_enabled = False

    # -------- REQUIRED METHOD FOR LANGCHAIN --------
    def _get_relevant_documents(self, query: str, **kwargs) -> List[Document]:
        combined: Dict[str, Dict[str, Any]] = {}

        filter_ = kwargs.get("filter")

        # ---------- DENSE SEARCH ----------
        if self.vector_store:
            dense_docs = self.vector_store.similarity_search(
                query=query,
                k=self.k,
                fetch_k=self.k * 1000,
                **kwargs,
            )
            print(len(dense_docs))
            for rank, doc in enumerate(dense_docs):
                if filter_:
                    if not all(doc.metadata.get(k) == v for k, v in filter_.items()):
                        continue

                text_key = normalize_text(doc.page_content)
                score = (self.k - rank) / self.k

                combined.setdefault(
                    text_key,
                    {"score": 0.0, "doc": doc},
                )
                combined[text_key]["score"] += score * self.dense_weight

        # ---------- SPARSE BM25 SEARCH ----------
        if self.bm25_enabled:
            scores = self.bm25.get_scores(query.split())
            top_idx = scores.argsort()[-self.k * 5 :][::-1]

            for idx in top_idx:
                doc: Document = self.bm25_docs[idx]

                if filter_:
                    if not all(doc.metadata.get(k) == v for k, v in filter_.items()):
                        continue

                text_key = normalize_text(doc.page_content)

                combined.setdefault(
                    text_key,
                    {"score": 0.0, "doc": doc},
                )
                combined[text_key]["score"] += scores[idx] * self.sparse_weight

        # ---------- SORT ----------
        docs = sorted(
            combined.values(),
            key=lambda x: x["score"],
            reverse=True,
        )
        docs = [item["doc"] for item in docs[: self.k]]

        # ---------- RERANK ----------
        if self.reranker and len(docs) > 1:
            docs = self.reranker(docs, query)

        return docs[: self.k]

    # -------- REQUIRED ASYNC VERSION --------
    async def _aget_relevant_documents(self, query: str) -> List[Document]:
        return self._get_relevant_documents(query)
