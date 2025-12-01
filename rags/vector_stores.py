from abc import ABC, abstractmethod
from typing import Optional

from langchain_core.documents import Document

from langchain_community.vectorstores.faiss import FAISS
from langchain_core.embeddings import Embeddings

from langchain_core.vectorstores import InMemoryVectorStore


class BaseVectorStore(ABC):
    @abstractmethod
    def add_documents(self, docs: list[Document]) -> None:
        pass

    @abstractmethod
    def similarity_search(self, query: str, k: int = 5, filter: Optional[dict] = None) -> list[Document]:
        pass


class FAISSStore(BaseVectorStore):
    def __init__(self, embeddings: Embeddings) -> None:
        self.embeddings = embeddings
        self.vectorstore: Optional[FAISS] = None

    def add_documents(self, docs: list[Document]) -> None:
        self.vectorstore = FAISS.from_documents(docs, self.embeddings)

    def similarity_search(self, query: str, k: int = 5, filter: Optional[dict] = None) -> list[Document]:
        if not self.vectorstore:
            raise ValueError("FAISS vectorstore is not initialized")
        return self.vectorstore.similarity_search(query, k=k, filter=filter)


class InMemoryStore(BaseVectorStore):
    def __init__(self, embeddings: Embeddings) -> None:
        self.embeddings = embeddings
        self.vectorstore: Optional[InMemoryVectorStore] = None

    def add_documents(self, docs: list[Document]) -> None:
        self.vectorstore = InMemoryVectorStore.from_documents(docs, self.embeddings)

    def similarity_search(self, query: str, k: int = 5, filter: Optional[dict] = None) -> list[Document]:
        if not self.vectorstore:
            raise ValueError("InMemory vectorstore is not initialized")
        return self.vectorstore.similarity_search(query, k=k, filter=filter)
