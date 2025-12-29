import asyncio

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
    documents,
    mmr_reranker,
)
from rags.metrics import run_context_precision, run_context_recall, run_rouge
from rags.utils import setup_logging

logger = setup_logging("main")


METRICS = {"context_precision": run_context_precision, "context_recall": run_context_recall, "rouge_score": run_rouge}


@hydra.main(config_path="config", config_name="rag", version_base="1.1")
def main(cfg: DictConfig) -> None:
    logger.info(cfg)

    embeddings: BaseEmbeddings = instantiate(cfg.embeddings)

    for doc in documents:
        doc.metadata["embedding"] = embeddings.embed_query(doc.page_content)

    vector_store: BaseVectorStore = instantiate(cfg.vector_store, embeddings=embeddings)

    retriever = HybridRetriever(
        vector_store=vector_store,
        k=3,
        reranker=mmr_reranker,
        bm25_corpus=documents,
    )

    logger.info(vector_store)
    vector_store.add_documents(documents=documents)
    results = vector_store.similarity_search(
        "LangChain provides abstractions to make working with LLMs easy",
        k=3,
        filter={"source": "tweet"},
    )
    for res in results:
        print(f"* {res.page_content} [{res.metadata['source']}]")
    print("-------------------------------------------------------------")
    results = retriever._get_relevant_documents("LangChain provides abstractions to make working with LLMs easy")
    for res in results:
        print(f"* {res.page_content} [{res.metadata['source']}]")


@hydra.main(config_path="config", config_name="rag", version_base="1.1")
def evaluate(cfg: DictConfig) -> None:
    if cfg.rag == "vanilla":
        logger.info(f"Starting evaluating {cfg.rag} rag")

        logger.info(f"Instantiating dataset from {cfg.dataset.path}")
        dataset: BaseDataset = instantiate(cfg.dataset)
        logger.info("Dataset instantiated")

        embeddings: BaseEmbeddings = instantiate(cfg.embeddings)
        logger.info("Embeddings instantiated")

        logger.info("Preparing dataset")
        dataset.prepare(embeddings)
        logger.info("Dataset prepared")

        vector_store: BaseVectorStore = instantiate(cfg.vector_store, embeddings=embeddings)
        logger.info("Vector store initialized")

        vector_store.add_documents(dataset.documents)
        logger.info("Context embeddings are in the vector store")

        llm: AsyncLangChainOpenAILLM = instantiate(cfg.llm)
        logger.info("LLM instantiated")

        retriever = HybridRetriever(
            vector_store=vector_store,
            k=cfg.retrieve_k,
            reranker=mmr_reranker,
        )
        logger.info("Retriever instantiated")

        rag = AsyncVanillaRAG(llm=llm, retriever=retriever, dataset=dataset, concurrency=cfg.concurrency)
        logger.info("VanillaRAG instantiated")

        results = rag.evaluate()
        # print(results)
        # context_precision_results = asyncio.run(
        #     run_context_precision(dataset=results, llm=llm, concurrency=cfg.concurrency, unit_mode=cfg.unit_mode)
        # )
        # # print(context_precision_results)
        # context_recall_results = asyncio.run(
        #     run_context_recall(dataset=results, llm=llm, concurrency=cfg.concurrency, unit_mode=cfg.unit_mode)
        # )
        # print(context_recall_results)
        # print(context_precision_results)

        result_dict = {"dataset": cfg.dataset.path, "unit_mode": cfg.unit_mode, "llm": cfg.llm.model_name}

        for metric in cfg.metrics:
            metric_result = asyncio.run(
                METRICS[metric](
                    dataset=results,
                    llm=llm,
                    concurrency=cfg.concurrency,
                    unit_mode=cfg.unit_mode,
                    rouge_type=cfg.rouge_type,
                )
            )
            result_dict.update({metric: metric_result})

        logger.info(result_dict)
    else:
        raise ValueError(f"Unimplemented or incorrect method: {cfg.name}, please check it")


if __name__ == "__main__":
    # main()
    evaluate()
