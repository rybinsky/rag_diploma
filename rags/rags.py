from abc import ABC, abstractmethod
from typing import Any, Dict, List

from .datasets import BaseDataset
from .embeddings import BaseEmbeddings
from .llm import LangChainOpenAILLM
from .vector_stores import BaseVectorStore


class BaseRAG(ABC):
    @abstractmethod
    def __init__(self, *args, **kwargs) -> None:
        pass

    @abstractmethod
    def evaluate(self, query, *args, **kwargs):
        pass


class VanillaRAG(BaseRAG):
    def __init__(
        self, llm: LangChainOpenAILLM, vector_store: BaseVectorStore, dataset: BaseDataset, embeddings: BaseEmbeddings
    ) -> None:
        self.llm = llm
        self.vector_store = vector_store
        self.dataset = dataset
        self.embeddings = embeddings

    def evaluate(self) -> List[Dict[str, Any]]:
        ragas_dataset = []

        for query in self.dataset.queries:
            pass

        return ragas_dataset
