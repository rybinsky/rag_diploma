import asyncio
import json
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from langchain_core.output_parsers import StrOutputParser
from langchain_core.tools import tool
from tqdm.asyncio import tqdm_asyncio

from .datasets import BaseDataset
from .llm import AsyncLangChainOpenAILLM
from .prompts import (
    AGENTIC_FINAL_PROMPT,
    AGENTIC_SYSTEM_PROMPT,
    QUERY_REWRITE_PROMPT,
    RERANK_PROMPT,
    SUMMARIZE_PROMPT,
)
from .retrievers import HybridRetriever
from .utils import (
    LLMRouter,
    TimingStats,
    build_profiling_result,
    detect_gpu_count,
    setup_logging,
)

logger = setup_logging("rags")

import re
from dataclasses import dataclass


def _stringify_model_output(out: Any) -> str:
    if hasattr(out, "content"):
        return out.content or ""
    return out if isinstance(out, str) else str(out)


def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None

    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass

    m = re.search(r"(\{.*\})", text, flags=re.DOTALL)
    if m:
        candidate = m.group(1)
        last = candidate.rfind("}")
        if last != -1:
            candidate = candidate[: last + 1]
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass

    return None


def _tool_schema(tools: Sequence[Any]) -> str:
    lines = []
    for t in tools:
        name = getattr(t, "name", t.__class__.__name__)
        desc = getattr(t, "description", "") or ""
        args_schema = getattr(t, "args_schema", None)
        args_hint = ""

        if args_schema is not None:
            try:
                fields = getattr(args_schema, "model_fields", None)
                if fields:
                    parts = []
                    for k, v in fields.items():
                        typ = getattr(v.annotation, "__name__", str(v.annotation))
                        parts.append(f"{k}: {typ}")
                    args_hint = ", ".join(parts)
            except Exception:
                args_hint = ""

        if args_hint:
            lines.append(f"- {name}({args_hint}): {desc}")
        else:
            lines.append(f"- {name}: {desc}")

    return "\n".join(lines)


def _format_history(steps: List[Tuple[Dict[str, Any], str]]) -> str:
    if not steps:
        return "None"
    out = []
    for i, (action, obs) in enumerate(steps, 1):
        out.append(f"Step {i} Action: {json.dumps(action, ensure_ascii=False)}")
        out.append(f"Step {i} Observation: {obs}")
    return "\n".join(out)


@dataclass
class CustomAgentExecutor:
    model: Any
    tools: Sequence[Any]
    system_prompt: str
    max_iterations: int = 8
    llm_semaphore: Optional[asyncio.Semaphore] = None
    tool_semaphore: Optional[asyncio.Semaphore] = None
    verbose: bool = False  # <<< NEW

    def _dbg(self, msg: str) -> None:
        if self.verbose:
            print(msg)

    async def ainvoke(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        self._dbg("[AGENT] start ainvoke")

        user_input = inputs.get("input", "")
        steps: List[Tuple[Dict[str, Any], str]] = []

        tool_map: Dict[str, Any] = {}
        for t in self.tools:
            tool_map[getattr(t, "name", t.__class__.__name__)] = t

        tools_text = _tool_schema(self.tools)

        instruction = f"""
You are an agent. You can call tools.

Available tools:
{tools_text}

You MUST respond with exactly one JSON object, in one of the two forms:

1) Tool call:
{{
  "type": "tool",
  "name": "<tool_name>",
  "args": {{ ... tool arguments ... }}
}}

2) Final answer:
{{
  "type": "final",
  "output": "<final answer text>"
}}

Rules:
- If you need info, call tools.
- Do NOT invent facts.
- If retriever_tool returns NO_DOCUMENTS_FOUND, you can still respond with a final answer explaining insufficient info.
- JSON only. No extra text.
""".strip()

        for step_i in range(self.max_iterations):
            self._dbg(f"[AGENT] iteration {step_i + 1}")

            history_text = _format_history(steps)

            prompt = f"""
{self.system_prompt}

{instruction}

User question:
{user_input}

Previous steps:
{history_text}

Now respond with JSON:
""".strip()

            if self.llm_semaphore is None:
                raw = _stringify_model_output(await self.model.ainvoke(prompt))
            else:
                self._dbg("[AGENT] waiting LLM semaphore")
                async with self.llm_semaphore:
                    raw = _stringify_model_output(await self.model.ainvoke(prompt))

            self._dbg(f"[AGENT] model response len={len(raw)}")

            data = _extract_json_object(raw)

            if not isinstance(data, dict) or "type" not in data:
                self._dbg("[AGENT] invalid json, returning raw as output")
                return {"output": raw, "intermediate_steps": steps}

            if data["type"] == "final":
                self._dbg("[AGENT] final answer")
                return {"output": str(data.get("output", "")), "intermediate_steps": steps}

            if data["type"] == "tool":
                tool_name = str(data.get("name", ""))
                self._dbg(f"[AGENT] tool call: {tool_name}")

                args = data.get("args") or {}
                if not isinstance(args, dict):
                    args = {}

                tool_obj = tool_map.get(tool_name)
                if tool_obj is None:
                    self._dbg(f"[AGENT] unknown tool: {tool_name}")
                    steps.append((data, f'{{"error":"UNKNOWN_TOOL","tool":"{tool_name}"}}'))
                    continue

                try:
                    if self.tool_semaphore is None:
                        obs = await tool_obj.ainvoke(args)
                    else:
                        self._dbg("[AGENT] waiting TOOL semaphore")
                        async with self.tool_semaphore:
                            obs = await tool_obj.ainvoke(args)
                except TypeError:
                    if self.tool_semaphore is None:
                        obs = await tool_obj.ainvoke(**args)
                    else:
                        self._dbg("[AGENT] waiting TOOL semaphore")
                        async with self.tool_semaphore:
                            obs = await tool_obj.ainvoke(**args)
                except Exception as e:
                    obs = json.dumps(
                        {"error": "TOOL_EXCEPTION", "message": str(e)},
                        ensure_ascii=False,
                    )

                if not isinstance(obs, str):
                    obs = _stringify_model_output(obs)

                steps.append(({"tool": tool_name, "args": args}, obs))
                self._dbg(f"[AGENT] tool {tool_name} done")
                continue

            self._dbg("[AGENT] unknown type, returning raw")
            return {"output": raw, "intermediate_steps": steps}

        self._dbg("[AGENT] max_iterations reached")
        return {
            "output": "Reached max_iterations without final answer.",
            "intermediate_steps": steps,
        }


def create_agent_custom(
    model: Any,
    tools: Sequence[Any],
    system_prompt: str,
    max_iterations: int = 8,
    llm_semaphore: Optional[asyncio.Semaphore] = None,
    tool_semaphore: Optional[asyncio.Semaphore] = None,
    verbose: bool = False,  # <<< NEW
) -> CustomAgentExecutor:
    return CustomAgentExecutor(
        model=model,
        tools=tools,
        system_prompt=system_prompt,
        max_iterations=max_iterations,
        llm_semaphore=llm_semaphore,
        tool_semaphore=tool_semaphore,
        verbose=verbose,
    )


class AsyncAgenticRAG:
    def __init__(
        self,
        llm: AsyncLangChainOpenAILLM,
        retriever: HybridRetriever,
        dataset: BaseDataset,
        concurrency: int = 8,
        planner_llm: Optional[AsyncLangChainOpenAILLM] = None,
        top_k: int = 5,
        max_iterations: int = 8,
        verbose: bool = False,  # <<< NEW
    ):
        self.concurrency = concurrency
        self.retriever = retriever
        self.dataset = dataset
        self.top_k = top_k
        self.max_iterations = max_iterations
        self.verbose = verbose  # <<< NEW

        gpu_count = detect_gpu_count()
        logger.info(f"Detected GPUs: {gpu_count}")

        self.llm_semaphore = asyncio.Semaphore(concurrency)
        self.tool_semaphore = asyncio.Semaphore(concurrency)
        self.retriever_semaphore = asyncio.Semaphore(concurrency)

        self.generator_router = LLMRouter([llm])
        self.planner_router = LLMRouter([planner_llm or llm])

        self.timing = TimingStats()

        self.agent_system_prompt = AGENTIC_SYSTEM_PROMPT
        self.final_prompt = AGENTIC_FINAL_PROMPT

        self.parser = StrOutputParser()

    def _dbg(self, msg: str) -> None:
        if self.verbose:
            print(msg)

    async def _evaluate_one(self, query: Dict[str, Any]) -> Dict[str, Any]:
        qid = query["id"]
        self._dbg(f"[Q {qid}] start")

        t0 = time.perf_counter()

        retriever_time_acc = 0.0
        llm_time_acc = 0.0

        retrieved_contexts: List[str] = []
        assembled_docs_text_parts: List[str] = []

        @tool
        async def retriever_tool(search_query: str, limit: int = 5) -> str:
            """Retrieve top-k relevant documents for the given query. Returns JSON."""
            nonlocal retriever_time_acc

            self._dbg(f"[RET {qid}] q='{search_query[:50]}' k={limit}")

            async with self.retriever_semaphore:
                r0 = time.perf_counter()
                docs = await asyncio.to_thread(
                    self.retriever._get_relevant_documents,
                    search_query,
                    filter={"id": query["id"]},
                )
                r1 = time.perf_counter()

            retriever_time_acc += r1 - r0
            self._dbg(f"[RET {qid}] done docs={len(docs)} t={r1 - r0:.2f}s")

            if not docs:
                return json.dumps({"error": "NO_DOCUMENTS_FOUND"}, ensure_ascii=False)

            payload = {"docs": [{"page_content": d.page_content} for d in docs]}
            return json.dumps(payload, ensure_ascii=False)

        @tool
        async def query_rewriter(original_query: str) -> str:
            """Rewrite the user query to improve retrieval recall."""
            nonlocal llm_time_acc

            self._dbg(f"[REWRITE {qid}] start")
            self._dbg(f"[REWRITE {qid}] waiting LLM semaphore")

            async with self.llm_semaphore:
                llm = await self.planner_router.get()
                p0 = time.perf_counter()
                prompt = QUERY_REWRITE_PROMPT.format(query=original_query)
                out = await llm.ainvoke(prompt)
                p1 = time.perf_counter()

            llm_time_acc += p1 - p0
            self._dbg(f"[REWRITE {qid}] done t={p1 - p0:.2f}s")
            return out.content if hasattr(out, "content") else str(out)

        @tool
        async def reranker(documents: str, question_text: str) -> str:
            """Re-rank documents by relevance to the question (no new facts)."""
            nonlocal llm_time_acc

            self._dbg(f"[RERANK {qid}] start")
            self._dbg(f"[RERANK {qid}] waiting LLM semaphore")

            async with self.llm_semaphore:
                llm = await self.generator_router.get()
                p0 = time.perf_counter()
                prompt = RERANK_PROMPT.format(question=question_text, documents=documents)
                out = await llm.ainvoke(prompt)
                p1 = time.perf_counter()

            llm_time_acc += p1 - p0
            self._dbg(f"[RERANK {qid}] done t={p1 - p0:.2f}s")
            return out.content if hasattr(out, "content") else str(out)

        @tool
        async def summarizer(text: str) -> str:
            """Summarize text keeping only essential factual info (no new facts)."""
            nonlocal llm_time_acc

            self._dbg(f"[SUM {qid}] start")
            self._dbg(f"[SUM {qid}] waiting LLM semaphore")

            async with self.llm_semaphore:
                llm = await self.generator_router.get()
                p0 = time.perf_counter()
                prompt = SUMMARIZE_PROMPT.format(text=text)
                out = await llm.ainvoke(prompt)
                p1 = time.perf_counter()

            llm_time_acc += p1 - p0
            self._dbg(f"[SUM {qid}] done t={p1 - p0:.2f}s")
            return out.content if hasattr(out, "content") else str(out)

        tools = [query_rewriter, retriever_tool, reranker, summarizer]

        self._dbg(f"[Q {qid}] waiting planner LLM")
        planner = await self.planner_router.get()
        self._dbg(f"[Q {qid}] got planner LLM")

        self._dbg(f"[Q {qid}] agent invoke start")
        a0 = time.perf_counter()

        agent_executor = create_agent_custom(
            model=planner,
            tools=tools,
            system_prompt=self.agent_system_prompt,
            max_iterations=self.max_iterations,
            llm_semaphore=self.llm_semaphore,
            tool_semaphore=self.tool_semaphore,
            verbose=self.verbose,  # <<< NEW
        )

        agent_out = await agent_executor.ainvoke({"input": query["question"]})

        a1 = time.perf_counter()
        llm_time_acc += a1 - a0
        self._dbg(f"[Q {qid}] agent invoke done t={a1 - a0:.2f}s")

        for _action, obs in agent_out.get("intermediate_steps", []):
            if not isinstance(obs, str):
                continue
            try:
                payload = json.loads(obs)
                if isinstance(payload, dict) and "docs" in payload:
                    docs = payload.get("docs") or []
                    pcs = [d.get("page_content") for d in docs if d.get("page_content")]
                    if pcs:
                        retrieved_contexts.extend(pcs)
                        assembled_docs_text_parts.append("\n\n".join(pcs))
            except Exception:
                assembled_docs_text_parts.append(obs)

        if not retrieved_contexts:
            docs_text = "NO_DOCUMENTS_FOUND"
        else:
            docs_text = "\n\n".join([p for p in assembled_docs_text_parts if p.strip()])

        self._dbg(f"[Q {qid}] final generation start")
        gen = await self.generator_router.get()

        self._dbg(f"[Q {qid}] final waiting LLM semaphore")
        async with self.llm_semaphore:
            f0 = time.perf_counter()
            messages = self.final_prompt.format_messages(
                question=query["question"],
                docs=docs_text,
            )
            final_out = await gen.ainvoke(messages)
            f1 = time.perf_counter()

        llm_time_acc += f1 - f0
        self._dbg(f"[Q {qid}] final generation done t={f1 - f0:.2f}s")

        await self.timing.add(retriever_time_acc, llm_time_acc)

        response = final_out.content if hasattr(final_out, "content") else str(final_out)

        logger.debug(
            f"[{qid}] retriever={retriever_time_acc:.3f}s "
            f"llm={llm_time_acc:.3f}s total={(time.perf_counter() - t0):.3f}s"
        )

        self._dbg(f"[Q {qid}] done in {time.perf_counter() - t0:.2f}s")

        return {
            "id": qid,
            "user_input": query["question"],
            "retrieved_contexts": retrieved_contexts,
            "response": response,
            "reference": query.get("answer"),
        }

    async def _evaluate_async(self) -> List[Dict[str, Any]]:
        total = len(self.dataset.questions_answers)
        self._dbg(f"[ASYNC] start _evaluate_async total={total}")

        tasks = []
        for q in self.dataset.questions_answers[:50]:
            self._dbg(f"[ASYNC] create task id={q['id']}")
            tasks.append(self._evaluate_one(q))

        self._dbg("[ASYNC] awaiting gather()")
        result = await tqdm_asyncio.gather(*tasks, desc="AsyncAgenticRAG eval", ncols=100)
        self._dbg("[ASYNC] finished gather()")
        return result

    def evaluate(self) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        self._dbg("[EVAL] start evaluate()")
        start = time.perf_counter()

        try:
            loop = asyncio.get_running_loop()
            self._dbg("[EVAL] got running event loop")
        except RuntimeError:
            loop = None
            self._dbg("[EVAL] no running event loop")

        if loop and loop.is_running():
            self._dbg("[EVAL] using run_coroutine_threadsafe")
            result = asyncio.run_coroutine_threadsafe(self._evaluate_async(), loop).result()
        else:
            self._dbg("[EVAL] using asyncio.run")
            result = asyncio.run(self._evaluate_async())

        profiling = build_profiling_result(
            elapsed=time.perf_counter() - start,
            timing=self.timing,
        )

        logger.info("====== PROFILING RESULTS ======")
        logger.info("Profiling results:\n%s", json.dumps(profiling, indent=2, ensure_ascii=False))

        self._dbg("[EVAL] finished evaluate()")
        return result, profiling
