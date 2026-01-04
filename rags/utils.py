import asyncio
import logging
import os
import re
import warnings
from dataclasses import dataclass, field
from functools import partial
from itertools import product
from logging import Logger
from typing import Dict, List

import numpy as np
from langchain_core.documents import Document

from .llm import AsyncLangChainOpenAILLM


class LLMRouter:
    def __init__(self, llms: List[AsyncLangChainOpenAILLM]):
        if not llms:
            raise ValueError("LLMRouter requires at least one llm")
        self.llms = llms
        self.idx = 0
        self.lock = asyncio.Lock()

    async def get(self) -> AsyncLangChainOpenAILLM:
        async with self.lock:
            llm = self.llms[self.idx]
            self.idx = (self.idx + 1) % len(self.llms)
            return llm


@dataclass
class TimingStats:
    retriever_times: List[float] = field(default_factory=list)
    llm_times: List[float] = field(default_factory=list)
    total_tasks: int = 0
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    async def add(self, retriever_t: float, llm_t: float):
        async with self.lock:
            self.retriever_times.append(retriever_t)
            self.llm_times.append(llm_t)
            self.total_tasks += 1


def setup_logging(name: str) -> Logger:
    warnings.filterwarnings("ignore")

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    if not logger.handlers:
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


def iterate_params(grid: dict):
    keys = list(grid)
    for combo in product(*(grid[k] for k in keys)):
        yield dict(zip(keys, combo))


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


def compute_percentiles(
    data: List[float],
    percentiles=(50, 90, 95, 99),
) -> Dict[int, float]:
    if not data:
        return {p: 0.0 for p in percentiles}

    arr = np.asarray(data, dtype=np.float64)
    values = np.percentile(arr, percentiles)
    return dict(zip(percentiles, values))


def build_profiling_result(*, elapsed: float, timing, ndigits: int = 3) -> dict:
    llm_stats = compute_percentiles(timing.llm_times)
    ret_stats = compute_percentiles(timing.retriever_times)

    avg_llm = float(np.mean(timing.llm_times)) if timing.llm_times else 0.0
    avg_ret = float(np.mean(timing.retriever_times)) if timing.retriever_times else 0.0
    round_n = partial(round, ndigits=ndigits)
    return {
        "total_samples": timing.total_tasks,
        "total_time_s": round_n(elapsed),
        "llm_latency": {
            "avg_s": round_n(avg_llm),
            "p50_s": round_n(llm_stats.get(50, 0.0)),
            "p90_s": round_n(llm_stats.get(90, 0.0)),
            "p95_s": round_n(llm_stats.get(95, 0.0)),
            "p99_s": round_n(llm_stats.get(99, 0.0)),
        },
        "retriever_latency": {
            "avg_s": round_n(avg_ret),
            "p50_s": round_n(ret_stats.get(50, 0.0)),
            "p90_s": round_n(ret_stats.get(90, 0.0)),
            "p95_s": round_n(ret_stats.get(95, 0.0)),
            "p99_s": round_n(ret_stats.get(99, 0.0)),
        },
    }
