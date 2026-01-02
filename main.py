import os

os.environ["HF_ENDPOINT"] = "http://huggingface.proxy"
os.environ["HF_HUB_DISABLE_XET"] = "1"

import asyncio
import json
from pathlib import Path

import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig

from rags import (
    AsyncLangChainOpenAILLM,
    AsyncVanillaRAG,
    BaseDataset,
    BaseEmbeddings,
    BaseVectorStore,
    HybridRetriever,
)
from rags.metrics import run_context_precision, run_context_recall, run_faithfulness, run_rouge
from rags.utils import iterate_params, mmr_reranker, setup_logging

logger = setup_logging("main")


METRICS = {
    "faithfulness": run_faithfulness,
    "context_recall": run_context_recall,
    "context_precision": run_context_precision,
    "rouge_score": run_rouge,
}


@hydra.main(config_path="config", config_name="rag", version_base="1.1")
def main(cfg: DictConfig) -> None:
    if cfg.rag == "vanilla":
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

        logger.info("Evaluating grid:")
        result_dict = {
            "dataset": cfg.dataset.path,
            "llm": cfg.llm.model_name,
            "concurrency": cfg.concurrency,
            "results": [],
        }

        for params in iterate_params(cfg.params_grid):
            current_results = params.copy()
            # retrieve params
            retrieve_k = params.get("retrieve_k", None)
            unit_mode = params.get("unit_mode", None)
            use_reranker = params.get("use_reranker", False)

            # parametrized retriever
            retriever = HybridRetriever(
                vector_store=vector_store,
                k=retrieve_k,
                reranker=mmr_reranker if use_reranker else None,
            )

            rag = AsyncVanillaRAG(llm=llm, retriever=retriever, dataset=dataset, concurrency=cfg.concurrency)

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

            logger.info("Results:\n%s", json.dumps(result_dict, indent=2, ensure_ascii=False))

            out_path = Path(cfg.dataset.path).parent / f"{cfg.rag}.json"
            with out_path.open("w", encoding="utf-8") as f:
                json.dump(result_dict, f, ensure_ascii=False, indent=2)
    else:
        raise ValueError(f"Unimplemented or incorrect method: {cfg.name}, please check it")


if __name__ == "__main__":
    main()
