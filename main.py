import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig
from ragas import EvaluationDataset
from ragas import evaluate as evaluate_rag
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import FactualCorrectness, Faithfulness, LLMContextRecall

from rags import (
    BaseDataset,
    BaseEmbeddings,
    BaseVectorStore,
    HybridRetriever,
    LangChainOpenAILLM,
    VanillaRAG,
    documents,
    mmr_reranker,
)
from utils import setup_logging

logger = setup_logging()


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
        logger.info("Instantiating embeddings")
        embeddings: BaseEmbeddings = instantiate(cfg.embeddings)
        logger.info("Embeddings instantiated")
        logger.info("Preparing dataset")
        dataset.prepare(embeddings)
        logger.info("Dataset prepared")
        vector_store: BaseVectorStore = instantiate(cfg.vector_store, embeddings=embeddings)
        logger.info("Vector store initialized")
        vector_store.add_documents(dataset.documents)
        logger.info("Context embeddings are in the vector store")
        logger.info("Instantiating LLM")
        llm: LangChainOpenAILLM = instantiate(cfg.llm)
        logger.info("LLM instantiated")
        logger.info("Instantiating retriever")
        retriever = HybridRetriever(
            vector_store=vector_store,
            k=5,
        )
        logger.info("Retriever instantiated")
        logger.info("Instantiating VanillaRAG")
        rag = VanillaRAG(llm=llm, retriever=retriever, dataset=dataset)
        logger.info("VanillaRAG instantiated")
        results = rag.evaluate()
        print(results)
        evaluation_dataset = EvaluationDataset.from_list(results)
        evaluator_llm = LangchainLLMWrapper(llm)

        result = evaluate_rag(
            dataset=evaluation_dataset,
            metrics=[LLMContextRecall(), Faithfulness(), FactualCorrectness()],
            llm=evaluator_llm,
        )
        print(result)
    else:
        raise ValueError(f"Unimplemented or incorrect method: {cfg.name}, please check it")
        # загрузить датасет
        # загрузить его эмбеддинги, и если их нет - заэмбедить
        # создать embeddings, vector_store
        # создать ретривер и сам раг
        # валидация рага


if __name__ == "__main__":
    # main()
    evaluate()
