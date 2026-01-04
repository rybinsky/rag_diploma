import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

import numpy as np
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from tqdm.asyncio import tqdm_asyncio

from .datasets import BaseDataset
from .llm import AsyncLangChainOpenAILLM
from .prompts import DEFAULT_TMPLT
from .retrievers import HybridRetriever
from .utils import LLMRouter, TimingStats, build_profiling_result, detect_gpu_count, format_docs, setup_logging

logger = setup_logging("rags")


class AsyncVanillaRAG:
    def __init__(
        self,
        llm: AsyncLangChainOpenAILLM,
        retriever: HybridRetriever,
        dataset: BaseDataset,
        concurrency: int = 8,
    ):
        self.concurrency = concurrency
        self.retriever = retriever
        self.dataset = dataset

        gpu_count = detect_gpu_count()
        logger.info(f"Detected GPUs: {gpu_count}")

        self.llm_semaphore = asyncio.Semaphore(concurrency)
        self.retriever_semaphore = asyncio.Semaphore(concurrency)

        self.llm_router = LLMRouter([llm])

        self.prompt = ChatPromptTemplate.from_template(DEFAULT_TMPLT)
        self.parser = StrOutputParser()

        self.timing = TimingStats()

    async def _evaluate_one(self, query: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.perf_counter()

        async with self.retriever_semaphore:
            r0 = time.perf_counter()
            relevant_docs = await asyncio.to_thread(
                self.retriever._get_relevant_documents,
                query["question"],
                filter={"id": query["id"]},
            )
            r1 = time.perf_counter()

        async with self.llm_semaphore:
            l0 = time.perf_counter()
            llm = await self.llm_router.get()
            qa_chain = self.prompt | llm | self.parser

            response = await qa_chain.ainvoke(
                {
                    "context": format_docs(relevant_docs),
                    "query": query["question"],
                }
            )
            l1 = time.perf_counter()

        retriever_t = r1 - r0
        llm_t = l1 - l0
        total_t = l1 - t0

        await self.timing.add(retriever_t, llm_t)

        logger.debug(f"[{query['id']}] " f"retriever={retriever_t:.3f}s " f"llm={llm_t:.3f}s " f"total={total_t:.3f}s")

        return {
            "id": query["id"],
            "user_input": query["question"],
            "retrieved_contexts": [d.page_content for d in relevant_docs],
            "response": response,
            "reference": query.get("answer"),
        }

    async def _evaluate_async(self) -> List[Dict[str, Any]]:
        tasks = [self._evaluate_one(q) for q in self.dataset.questions_answers]

        return await tqdm_asyncio.gather(
            *tasks,
            desc="AsyncVanillaRAG eval",
            ncols=100,
        )

    def evaluate(self) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        start = time.perf_counter()

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            result = asyncio.run_coroutine_threadsafe(self._evaluate_async(), loop).result()
        else:
            result = asyncio.run(self._evaluate_async())

        profiling = build_profiling_result(
            elapsed=time.perf_counter() - start,
            timing=self.timing,
        )

        logger.info("====== PROFILING RESULTS ======")
        logger.info("Profiling results:\n%s", json.dumps(profiling, indent=2, ensure_ascii=False))
        return result, profiling
