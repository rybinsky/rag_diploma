from typing import Any, Dict, List

from langchain_core.documents import Document

from .llm import AsyncLangChainOpenAILLM
from .utils import detect_gpu_count, setup_logging

logger = setup_logging("rags")


def format_docs(relevant_docs: List[Document]) -> str:
    return "\n".join(doc.page_content for doc in relevant_docs)


import asyncio

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from tqdm.asyncio import tqdm_asyncio

from .datasets import BaseDataset
from .prompts import DEFAULT_TMPLT
from .retrievers import HybridRetriever


class LLMRouter:
    def __init__(self, llms: List[AsyncLangChainOpenAILLM]):
        self.llms = llms
        self.idx = 0
        self.lock = asyncio.Lock()

    async def get(self) -> AsyncLangChainOpenAILLM:
        async with self.lock:
            llm = self.llms[self.idx]
            self.idx = (self.idx + 1) % len(self.llms)
            return llm


class AsyncVanillaRAG:
    def __init__(
        self, llm: AsyncLangChainOpenAILLM, retriever: HybridRetriever, dataset: BaseDataset, concurrency: int = 4
    ):
        self.retriever = retriever
        self.dataset = dataset

        gpu_count = detect_gpu_count()
        concurrency = gpu_count * concurrency

        logger.info(f"Detected GPUs: {gpu_count}")
        logger.info(f"Max concurrency: {concurrency}")

        # если передан один llm — клонируем под каждый GPU
        if isinstance(llm, list):
            llms = llm
        else:
            llms = [llm for _ in range(gpu_count)]

        self.llm_router = LLMRouter(llms)
        self.semaphore = asyncio.Semaphore(concurrency)

    async def _evaluate_one(self, query: Dict[str, Any]):
        async with self.semaphore:
            llm = await self.llm_router.get()

            qa_chain = ChatPromptTemplate.from_template(DEFAULT_TMPLT) | llm | StrOutputParser()

            relevant_docs = self.retriever._get_relevant_documents(
                query["question"],
                filter={"id": query["id"]},
            )

            response = await qa_chain.ainvoke(
                {
                    "context": format_docs(relevant_docs),
                    "query": query["question"],
                }
            )

            return {
                "user_input": query["question"],
                "retrieved_contexts": [d.page_content for d in relevant_docs],
                "response": response,
                "reference": query["answer"],
            }

    async def _evaluate_async(self) -> List[Dict[str, Any]]:
        tasks = [self._evaluate_one(q) for q in self.dataset.questions_answers[:2]]

        return await tqdm_asyncio.gather(
            *tasks,
            desc="Валидация VanillaRAG",
            ncols=100,
        )

    def evaluate(self) -> List[Dict[str, Any]]:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            return asyncio.run_coroutine_threadsafe(self._evaluate_async(), loop).result()

        return asyncio.run(self._evaluate_async())
