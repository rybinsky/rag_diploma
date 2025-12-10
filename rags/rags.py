from abc import ABC, abstractmethod
from typing import Any, Dict, List

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from .datasets import BaseDataset
from .llm import LangChainOpenAILLM
from .prompts import DEFAULT_TMPLT
from .retrievers import HybridRetriever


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
        self.retriever = retriever
        self.qa_chain = ChatPromptTemplate.from_template(DEFAULT_TMPLT) | llm | StrOutputParser()

    def evaluate(self) -> List[Dict[str, Any]]:
        ragas_dataset = []

        for query in self.dataset.questions_answers:
            relevant_docs = self.retriever.invoke(query["question"])
            response = self.qa_chain.invoke({"context": format_docs(relevant_docs), "query": query["question"]})
            ragas_dataset.append(
                {
                    "user_input": query["question"],
                    "retrieved_contexts": [rdoc.page_content for rdoc in relevant_docs],
                    "response": response,
                    "reference": query["answer"],
                }
            )

        return ragas_dataset
