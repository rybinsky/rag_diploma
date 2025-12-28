from abc import ABC, abstractmethod
from typing import Any, Dict, List

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from tqdm import tqdm

from .datasets import BaseDataset
from .llm import AsyncLangChainOpenAILLM
from .prompts import DEFAULT_TMPLT
from .retrievers import HybridRetriever
from .utils import setup_logging

logger = setup_logging("rags")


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
    def __init__(self, llm: AsyncLangChainOpenAILLM, retriever: HybridRetriever, dataset: BaseDataset) -> None:
        self.dataset = dataset
        self.retriever = retriever
        self.qa_chain = ChatPromptTemplate.from_template(DEFAULT_TMPLT) | llm | StrOutputParser()

    def evaluate(self) -> List[Dict[str, Any]]:
        ragas_dataset = []

        for query in tqdm(self.dataset.questions_answers, desc="Валидация VanillaRAG", ncols=100):
            relevant_docs = self.retriever._get_relevant_documents(query["question"], filter={"id": query["id"]})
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


class AgenticRAG(BaseRAG):
    def __init__(
        self,
        retriever: HybridRetriever,
        generator_llm: AsyncLangChainOpenAILLM,
        planner_llm: AsyncLangChainOpenAILLM = None,
        top_k: int = 5,
    ):
        self.retriever = retriever
        self.generator_llm = generator_llm
        self.planner_llm = planner_llm or generator_llm
        self.top_k = top_k

        @tool
        def retriever_tool(query: str, limit: int = 5) -> str:
            """Retrieve top-k relevant documents for the given query.

            Args:
                query: search or reformulated question
                limit: how many documents to retrieve
            """
            docs = self.retriever._get_relevant_documents(query, k=limit)
            if not docs:
                return "NO_DOCUMENTS_FOUND"
            return format_docs(docs)

        @tool
        def query_rewriter(query: str) -> str:
            """Rewrite a user query to improve retrieval recall.

            Args:
                query: original user query
            """
            prompt = "Переформулируй запрос так, чтобы улучшить поиск документов. " "Сохрани смысл.\nЗапрос:\n" + query
            out = self.planner_llm.invoke(prompt)
            return out.content if hasattr(out, "content") else str(out)

        @tool
        def summarizer(text: str) -> str:
            """Summarize long documents keeping only essential facts.

            Args:
                text: large chunk of retrieved documents
            """
            prompt = "Суммируй текст, сохраняя ключевые факты и избегая воды:\n" + text
            out = self.generator_llm.invoke(prompt)
            return out.content if hasattr(out, "content") else str(out)

        @tool
        def reranker(documents: str, query: str) -> str:
            """Re-rank documents by relevance to the provided query.

            Args:
                documents: concatenated documents
                query: question for ranking
            """
            prompt = (
                "Отранжируй документы по релевантности запросу.\n"
                f"Запрос: {query}\n\nДокументы:\n{documents}\n"
                "Выведи отсортированные документы (от самого важного)."
            )
            out = self.generator_llm.invoke(prompt)
            return out.content if hasattr(out, "content") else str(out)

        self.tools = [
            retriever_tool,
            query_rewriter,
            summarizer,
            reranker,
        ]

        self.agent_prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    (
                        "Ты — агент RAG. У тебя есть инструменты:\n"
                        "- retriever_tool: поиск документов\n"
                        "- query_rewriter: улучшение запроса\n"
                        "- summarizer: сокращение больших текстов\n"
                        "- reranker: переранжирование найденных документов\n\n"
                        "Ход работы:\n"
                        "1) Проанализируй вопрос\n"
                        "2) При необходимости переформулируй (query_rewriter)\n"
                        "3) Найди документы (retriever_tool)\n"
                        "4) Отсортируй (reranker)\n"
                        "5) Сократи (summarizer)\n"
                        "6) Собери факты и подготовь ответ\n"
                        "Ты можешь делать несколько шагов. Не придумывай фактов."
                    ),
                ),
                ("human", "{input}"),
            ]
        )

        self.agent = create_agent(
            llm=self.planner_llm.llm,
            tools=self.tools,
            prompt=self.agent_prompt,
            max_iterations=8,
            handle_parsing_errors=True,
            verbose=False,
        )

        self.final_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", "Сформируй финальный фактологический ответ ТОЛЬКО из документов."),
                ("human", "Вопрос:\n{question}\n\nДокументы:\n{docs}\n\nОтвет:"),
            ]
        )

    def evaluate(self, query: str, *args, **kwargs) -> List[Dict[str, Any]]:
        agent_out = self.agent.invoke({"input": query})

        collected = []
        for action, obs in agent_out.get("intermediate_steps", []):
            if isinstance(obs, str) and obs != "NO_DOCUMENTS_FOUND":
                collected.append(obs)

        docs_text = "\n\n".join(collected) if collected else "NO_DOCUMENTS_FOUND"

        messages = self.final_prompt.format_messages(
            question=query,
            docs=docs_text,
        )
        final_llm_out = self.generator_llm.llm.invoke(messages)
        final_answer = final_llm_out.content if hasattr(final_llm_out, "content") else str(final_llm_out)

        return [
            {
                "query": query,
                "final_answer": final_answer,
                "docs": docs_text,
                "agent_trace": agent_out,
            }
        ]
