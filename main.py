import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig

from rags import (
    BaseEmbeddings,
    BaseVectorStore,
    HybridRetriever,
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
        filter={"source": "tweet"},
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
    results = retriever._get_relevant_documents(
        "LangChain provides abstractions to make working with LLMs easy"
    )
    for res in results:
        print(f"* {res.page_content} [{res.metadata['source']}]")


if __name__ == "__main__":
    main()
