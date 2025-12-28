import logging
import os
import re
import warnings
from logging import Logger
from typing import List

import numpy as np
from langchain_core.documents import Document


def setup_logging(name: str) -> Logger:
    warnings.filterwarnings("ignore")

    logging.getLogger("hydra").setLevel(logging.CRITICAL)
    logging.getLogger("hydra.core").setLevel(logging.CRITICAL)

    logging.getLogger().handlers.clear()

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s"))

    logger.addHandler(handler)
    logger.propagate = False

    return logger


def detect_gpu_count() -> int:
    env = os.environ.get("CUDA_VISIBLE_DEVICES") or os.environ.get("NVIDIA_VISIBLE_DEVICES")

    if not env or env == "all":
        return 1

    return len(env.split(","))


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


def format_docs(relevant_docs: List[Document]) -> str:
    return "\n".join(doc.page_content for doc in relevant_docs)
