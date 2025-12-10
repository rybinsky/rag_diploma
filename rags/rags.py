from abc import ABC, abstractmethod
from typing import Any, Dict, List

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from .datasets import BaseDataset
from .embeddings import BaseEmbeddings
from .llm import LangChainOpenAILLM
from .prompts import DEFAULT_TMPLT
from .retrievers import HybridRetriever
from .vector_stores import BaseVectorStore


def format_docs(relevant_docs: List[Document]) -> str:
    return "\n".join(doc.page_content for doc in relevant_docs)


class BaseRAG(ABC):
    @abstractmethod
    def __init__(self, *args, **kwargs) -> None:
        pass

    @abstractmethod
    def evaluate(self, query, *args, **kwargs) -> List[Dict[str, Any]]:
        pass


class VanillaRAG(BaseRAG):
    def __init__(self, llm: LangChainOpenAILLM, retriever: HybridRetriever, dataset: BaseDataset) -> None:
        self.dataset = dataset
        self.qa_chain = ChatPromptTemplate.from_template(DEFAULT_TMPLT) | retriever | llm | StrOutputParser()

    def evaluate(self) -> List[Dict[str, Any]]:
        ragas_dataset = []

        for query in self.dataset.queries:
            pass

        return ragas_dataset
