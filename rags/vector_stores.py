from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional, Union

from langchain_community.vectorstores.faiss import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore, VectorStoreRetriever


class BaseVectorStore(ABC):
    def __init__(self):
        self.vectorstore: Optional[Union[FAISS, InMemoryVectorStore]] = None

    @abstractmethod
    def add_documents(self, documents: List[Document]) -> None:
        pass

    def as_retriever(self, **kwargs) -> VectorStoreRetriever:
        return self.vectorstore.as_retriever(**kwargs)

    def similarity_search(
        self, query: str, k: int = 5, filter: Optional[Dict[str, Any]] = None
    ) -> List[Document]:
        if self.vectorstore is None:
            raise ValueError(f"{type(self).__name__} vectorstore is not initialized")

        filter_callable: Optional[Callable[[Document], bool]] = None
        if filter is not None:
            filter_callable = lambda doc: all(
                doc.metadata.get(k) == v for k, v in filter.items()
            )

        return self.vectorstore.similarity_search(
            query=query, k=k, filter=filter_callable
        )


class FAISSStore(BaseVectorStore):
    def __init__(self, embeddings: Embeddings) -> None:
        super().__init__()
        self.embeddings = embeddings

    def add_documents(self, documents: List[Document]) -> None:
        self.vectorstore = FAISS.from_documents(documents, self.embeddings)


class InMemoryStore(BaseVectorStore):
    def __init__(self, embeddings: Embeddings) -> None:
        super().__init__()
        self.embeddings = embeddings

    def add_documents(self, documents: List[Document]) -> None:
        self.vectorstore = InMemoryVectorStore.from_documents(
            documents, self.embeddings
        )
