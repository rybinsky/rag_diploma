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


class BaseDataset(ABC):
    def __init__(self, path: str, embeddings_path: str) -> None:
        self.path = path
        self.embeddings_path = embeddings_path
        self.questions_answers: List[Dict[str, str]] = []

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
        data = pd.read_parquet(self.path)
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

    def prepare(self, embedds_path: str, embeddings: BaseEmbeddings) -> List[Document]:
        """Prepare dataset into List[Documents] with the necessary meta."""
        if os.path.exists(embedds_path):
            logger.info(f"Dataset '{self.path}' already embedded into '{embedds_path}'")
            documents = joblib.load(embedds_path)
            return documents

        # prepare for embedding
        data = self._load()
        rag_samples = self._to_vector_store_samples(data)

        documents: List[Document] = []

        for sample in tqdm(rag_samples):
            self.questions_answers.append({"question": sample["question"], "answer": sample["ground_truth"]})
            for ctx in sample["contexts"]:
                documents.append(
                    Document(page_content=ctx, metadata={"id": sample["id"], "embedding": embeddings.embed_query(ctx)})
                )
        joblib.dump(documents, embedds_path)
        return documents
