import ast
import logging
import os
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

import joblib
import pandas as pd
from langchain_core.documents import Document
from tqdm import tqdm

from .embeddings import BaseEmbeddings

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("dataset")


def sanitize_text(text: str) -> str:
    return text.encode("utf-8", errors="ignore").decode("utf-8", errors="ignore")


class BaseDataset(ABC):
    def __init__(self, embeds_path: str, qa_path: str, path: str) -> None:
        self.path = path
        self.embeds_path = embeds_path
        self.qa_path = qa_path
        self.documents: Optional[List[Document]] = None
        self.questions_answers: Optional[List[Dict[str, Any]]] = None

    @abstractmethod
    def _load(self) -> pd.DataFrame:
        """Load dataset and return raw pandas DataFrame."""
        pass

    @abstractmethod
    def _to_vector_store_samples(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        """
        Convert raw dataset into standard RAG format:
        {
                    "id": int,
                    "question": str,
                    "ground_truth": str,
                    "contexts": list[str],
                }
        """
        pass

    @abstractmethod
    def prepare(self, embedds_path: str, embeddings: BaseEmbeddings) -> List[Document]:
        """Prepare dataset into List[Documents] with the necessary meta."""
        pass


class WikiMultihopQADataset(BaseDataset):
    def _load(self) -> None:
        data = pd.read_parquet(self.path).head(n=250)
        logger.info(f"Data from '{self.path}' successfully loaded")
        return data

    def _to_vector_store_samples(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        samples = []

        for row in tqdm(df.itertuples(index=False), total=len(df), desc="Подготовка RAG-сэмплов", ncols=100):
            contexts = [" ".join(sentences) for _, sentences in ast.literal_eval(row.context)]
            samples.append(
                {
                    "id": row[0],
                    "question": row.question,
                    "ground_truth": row.answer,
                    "contexts": contexts,
                }
            )

        return samples

    def prepare(self, embeddings: BaseEmbeddings) -> None:
        """Prepare dataset into List[Documents] with the necessary meta."""
        if os.path.exists(self.embeds_path) and os.path.exists(self.qa_path):
            documents = joblib.load(self.embeds_path)
            questions_answers = joblib.load(self.qa_path)
            self.documents = documents
            self.questions_answers = questions_answers
            logger.info(f"Dataset '{self.path}' already embedded into '{self.embeds_path}' and QA in '{self.qa_path}'")
            return

        # prepare for embedding
        data = self._load()
        logger.info(f"Total rows in data: {len(data)}")
        rag_samples = self._to_vector_store_samples(data)

        documents: List[Document] = []
        questions_answers: List[Dict[str, Any]] = []

        for sample in tqdm(rag_samples):
            contexts_embeddings = []
            for ctx in sample["contexts"]:
                ctx = sanitize_text(ctx)
                embed = embeddings.embed_query(ctx)
                if embed:
                    contexts_embeddings.append(embed)

            if len(contexts_embeddings) == len(sample["contexts"]):
                questions_answers.append(
                    {"question": sample["question"], "answer": sample["ground_truth"], "id": sample["id"]}
                )
                for ctx, embed in zip(sample["contexts"], contexts_embeddings):
                    ctx = sanitize_text(ctx)
                    documents.append(Document(page_content=ctx, metadata={"id": sample["id"], "embedding": embed}))
        logger.info(f"Total questions with context found and embedded: {len(questions_answers)}")

        joblib.dump(documents, self.embeds_path)
        joblib.dump(questions_answers, self.qa_path)
        self.documents = documents
        self.questions_answers = questions_answers
