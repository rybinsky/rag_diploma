import asyncio
import json
from pathlib import Path

import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig

from rags import (
    AsyncAgenticRAG,
    AsyncGraphRAGPerId,
    AsyncLangChainOpenAILLM,
    AsyncVanillaRAG,
    BaseDataset,
    BaseEmbeddings,
    BaseVectorStore,
    HybridRetriever,
)
from rags.metrics import (
    run_context_precision,
    run_context_recall,
    run_faithfulness,
    run_rouge,
)
from rags.utils import iterate_params, mmr_reranker, setup_logging

logger = setup_logging("main")

METRICS = {
    "faithfulness": run_faithfulness,
    "context_recall": run_context_recall,
    "context_precision": run_context_precision,
    "rouge_score": run_rouge,
}


def _params_key(params: dict) -> str:
    """
    Stable key for a run config.
    Change ONLY if run semantics change.
    """
    return json.dumps(
        {
            # retrieval
            "retrieve_k": params.get("retrieve_k", None),
            "unit_mode": params.get("unit_mode", None),
            "use_reranker": bool(params.get("use_reranker", False)),
            # agentic-only knobs (safe to include; will be None for vanilla)
            "top_k": params.get("top_k", None),
            "max_iterations": params.get("max_iterations", None),
        },
        ensure_ascii=False,
        sort_keys=True,
    )


def _safe_write_json(path: Path, obj: dict) -> None:
    """
    Atomic json write (avoid corrupted file on crash).
    """
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    tmp.replace(path)


@hydra.main(config_path="config", config_name="rag", version_base="1.1")
def main(cfg: DictConfig) -> None:
    # allow both
    if cfg.rag not in ("vanilla", "agentic", "graph"):
        raise ValueError(f"Unimplemented or incorrect method: '{cfg.rag}', please check it")

    logger.info(f"Starting evaluating {cfg.rag} rag")

    logger.info(f"Instantiating dataset from {cfg.dataset.path}")
    dataset: BaseDataset = instantiate(cfg.dataset)
    logger.info("Dataset instantiated")

    embeddings: BaseEmbeddings = instantiate(cfg.embeddings)

    logger.info("Preparing dataset")
    dataset.prepare(embeddings)
    logger.info("Dataset prepared")

    vector_store: BaseVectorStore = instantiate(cfg.vector_store, embeddings=embeddings)
    logger.info("Vector store initialized")

    vector_store.add_documents(dataset.documents)
    logger.info("Context embeddings are in the vector store")

    llm: AsyncLangChainOpenAILLM = instantiate(cfg.llm)

    # Optional planner LLM (for agentic). If you later add cfg.planner_llm, plug it here.
    planner_llm = None
    if cfg.rag == "agentic":
        planner_llm = instantiate(cfg.llm)

    out_path = Path(cfg.dataset.path).parent / f"{cfg.rag}.json"

    # ===== resume logic =====
    if out_path.exists():
        logger.info(f"Found existing results file, resuming from {out_path}")
        with out_path.open("r", encoding="utf-8") as f:
            result_dict = json.load(f)

        # keep metadata current
        result_dict["dataset"] = cfg.dataset.path
        result_dict["llm"] = cfg.llm.model_name
        result_dict["concurrency"] = cfg.concurrency
        result_dict["rag"] = cfg.rag
        if cfg.rag == "agentic":
            result_dict["planner_llm"] = cfg.llm.model_name
        result_dict.setdefault("results", [])
    else:
        result_dict = {
            "dataset": cfg.dataset.path,
            "llm": cfg.llm.model_name,
            "concurrency": cfg.concurrency,
            "rag": cfg.rag,
            "results": [],
        }
        if cfg.rag == "agentic":
            result_dict["planner_llm"] = cfg.llm.model_name

    done = {_params_key(r) for r in result_dict["results"]}
    logger.info(f"Already completed runs: {len(done)}")

    logger.info("Evaluating grid")

    for params in iterate_params(cfg.params_grid):
        run_key = _params_key(params)
        if run_key in done:
            logger.info(f"Skipping already completed params: {params}")
            continue

        current_results = params.copy()

        # retrieve params
        retrieve_k = params.get("retrieve_k", None)
        unit_mode = params.get("unit_mode", None)
        use_reranker = params.get("use_reranker", False)

        # agentic params (optional)
        top_k = params.get("top_k", retrieve_k or 5)
        max_iterations = params.get("max_iterations", 8)

        retriever = HybridRetriever(
            vector_store=vector_store,
            k=retrieve_k,
            reranker=mmr_reranker if use_reranker else None,
        )

        if cfg.rag == "vanilla":
            rag = AsyncVanillaRAG(
                llm=llm,
                retriever=retriever,
                dataset=dataset,
                concurrency=cfg.concurrency,
            )
        elif cfg.rag == "agentic":
            rag = AsyncAgenticRAG(
                llm=llm,
                retriever=retriever,
                dataset=dataset,
                concurrency=cfg.concurrency,
                planner_llm=planner_llm,
                top_k=top_k,
                max_iterations=max_iterations,
            )
        else:
            rag = AsyncGraphRAGPerId(
                llm=llm,
                embeddings=embeddings,
                dataset=dataset,
                local_cfg=instantiate(cfg.graphrag_local),
                index_cfg=instantiate(cfg.graphrag_index),
                concurrency=cfg.concurrency,
            )

        try:
            results, profiling = rag.evaluate()
            current_results.update(profiling)
            for metric in cfg.metrics:
                metric_result = asyncio.run(
                    METRICS[metric](
                        dataset=results,
                        llm=llm,
                        concurrency=cfg.concurrency,
                        unit_mode=unit_mode,
                        rouge_type=cfg.rouge_type,
                    )
                )
                current_results.update({metric: metric_result})

            logger.info(f"Finished evaluating for {params}")

            result_dict["results"].append(current_results)
            done.add(run_key)

            logger.info(
                "Results:\n%s",
                json.dumps(result_dict, indent=2, ensure_ascii=False),
            )

            _safe_write_json(out_path, result_dict)

        except Exception:
            logger.exception(f"Run failed for params={params}. Progress saved; re-run will resume.")
            _safe_write_json(out_path, result_dict)
            raise


if __name__ == "__main__":
    main()
