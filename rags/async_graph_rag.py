import asyncio
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, DefaultDict, Dict, List, Tuple

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from tqdm.asyncio import tqdm_asyncio

from .datasets import BaseDataset
from .graphrag.configs import (
    GraphRAGLocalConfig,
    PerIdGraphRAGIndexConfig,
)
from .graphrag.index_manager import PerIdGraphRAGIndexManager
from .graphrag.local_context import _GraphRAGLocalContextBuilder
from .graphrag.utils import extract_retrieved_contexts
from .llm import AsyncLangChainOpenAILLM
from .prompts import DEFAULT_TMPLT
from .utils import (
    LLMRouter,
    TimingStats,
    build_profiling_result,
    detect_gpu_count,
    setup_logging,
)

logger = setup_logging("rags.graphrag")


class AsyncGraphRAGPerId:
    """
    Для каждого sample id строит (или переиспользует) отдельный GraphRAG индекс,
    затем делает Local Search и генерит ответ.

    Адаптировано под WikiMultihopQADataset:
      - documents: List[Document(page_content=ctx, metadata={"id": sample_id, "embedding": ...})]
      - questions_answers: List[{"id":..., "question":..., "answer":...}]
    """

    def __init__(
        self,
        llm: AsyncLangChainOpenAILLM,
        dataset: BaseDataset,
        local_cfg: GraphRAGLocalConfig,
        index_cfg: PerIdGraphRAGIndexConfig,
        concurrency: int = 4,
    ):
        self.concurrency = concurrency
        self.dataset = dataset

        gpu_count = detect_gpu_count()
        logger.info(f"Detected GPUs: {gpu_count}")

        self.llm_semaphore = asyncio.Semaphore(concurrency)
        self.graphrag_semaphore = asyncio.Semaphore(max(1, concurrency // 2))

        self.llm_router = LLMRouter([llm])
        self.prompt = ChatPromptTemplate.from_template(DEFAULT_TMPLT)
        self.parser = StrOutputParser()
        self.timing = TimingStats()

        self.index_manager = PerIdGraphRAGIndexManager(index_cfg)
        self.local_cfg_template = local_cfg

        self._builders: Dict[str, _GraphRAGLocalContextBuilder] = {}

        # ✅ ВАЖНО: строим мапу id -> list[text] один раз
        self._docs_by_id: Dict[str, List[str]] = self._build_docs_by_id()

    def _build_docs_by_id(self) -> Dict[str, List[str]]:
        """
        Под твой датасет: берём documents и группируем по metadata["id"].
        Это делается один раз при создании RAG (быстро и удобно).
        """
        docs = getattr(self.dataset, "documents", None)
        if not docs:
            raise RuntimeError("Dataset.documents is empty. Did you call dataset.prepare(...) ?")

        grouped: DefaultDict[str, List[str]] = defaultdict(list)
        missing = 0

        for d in docs:
            md = getattr(d, "metadata", {}) or {}
            sid = md.get("id", None)
            if sid is None:
                missing += 1
                continue
            grouped[str(sid)].append(getattr(d, "page_content", str(d)))

        if missing:
            logger.warning(f"{missing} documents have no metadata['id'] and were ignored.")

        logger.info(f"Built docs_by_id: {len(grouped)} ids")
        return dict(grouped)

    def _get_docs_for_id(self, sample_id: Any) -> List[str]:
        sid = str(sample_id)
        if sid not in self._docs_by_id:
            raise RuntimeError(
                f"No documents found for sample_id={sample_id}. "
                "Expected dataset.documents metadata to contain {'id': <sample_id>}."
            )
        return self._docs_by_id[sid]

    def _get_builder_for_id(self, sample_id: Any, index_dir: Path) -> _GraphRAGLocalContextBuilder:
        sid = str(sample_id)
        if sid in self._builders:
            return self._builders[sid]

        cfg = GraphRAGLocalConfig(**{**self.local_cfg_template.__dict__, "index_dir": str(index_dir)})
        builder = _GraphRAGLocalContextBuilder(cfg)
        self._builders[sid] = builder
        return builder

    async def _evaluate_one(self, query: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        sample_id = query["id"]
        question = query["question"]

        async with self.graphrag_semaphore:
            r0 = time.perf_counter()

            # ✅ docs_text берём из заранее построенной мапы (без скана каждый раз)
            docs_text = await asyncio.to_thread(self._get_docs_for_id, sample_id)

            # ✅ индекс создаётся только если нет .ready/output
            index_dir = await asyncio.to_thread(self.index_manager.ensure_index, sample_id, docs_text)

            builder = self._get_builder_for_id(sample_id, index_dir)

            # build_context всегда выполняется (это retrieval)
            context_text, context_records = await asyncio.to_thread(builder.build_context, question)
            r1 = time.perf_counter()

        retrieved_contexts = extract_retrieved_contexts(context_text, context_records)

        async with self.llm_semaphore:
            l0 = time.perf_counter()
            llm = await self.llm_router.get()
            qa_chain = self.prompt | llm | self.parser
            response = await qa_chain.ainvoke({"context": context_text, "query": question})
            l1 = time.perf_counter()

        graphrag_t = r1 - r0
        llm_t = l1 - l0
        total_t = l1 - t0

        await self.timing.add(graphrag_t, llm_t)

        logger.debug(f"[{sample_id}] graphrag(index+ctx)={graphrag_t:.3f}s llm={llm_t:.3f}s total={total_t:.3f}s")

        return {
            "id": sample_id,
            "user_input": question,
            "retrieved_contexts": retrieved_contexts,
            "response": response,
            "reference": query.get("answer"),
        }

    async def _evaluate_async(self) -> List[Dict[str, Any]]:
        tasks = [self._evaluate_one(q) for q in self.dataset.questions_answers]
        return await tqdm_asyncio.gather(*tasks, desc="AsyncGraphRAGPerId eval", ncols=100)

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
