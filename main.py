from omegaconf import DictConfig
import hydra

from rags import BaseVectorStore, documents

from hydra.utils import instantiate

from utils import setup_logging

logger = setup_logging()

@hydra.main(config_path="config", config_name="rag", version_base="1.1")
def main(cfg: DictConfig) -> None:
    logger.info(cfg)
    
    vector_store: BaseVectorStore = instantiate(cfg.vector_store)
    logger.info(vector_store)
    vector_store.add_documents(documents=documents)
    results = vector_store.similarity_search(
        "LangChain provides abstractions to make working with LLMs easy",
        k=2,
        filter={"source": "tweet"},
    )
    for res in results:
        print(f"* {res.page_content} [{res.metadata}]")


if __name__ == "__main__":
    main()
