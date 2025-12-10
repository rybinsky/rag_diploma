import ast
import logging
import os
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

import pandas as pd
from langchain_core.documents import Document

from .embeddings import BaseEmbeddings

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("dataset")


class BaseDataset(ABC):
    def __init__(self, path: str) -> None:
        self.path = path
        self.data: Optional[pd.DataFrame] = None
        self.questions_answers: List[Dict[str, str]] = []

    @abstractmethod
    def load(self) -> pd.DataFrame:
        """Load dataset and return raw pandas DataFrame."""
        pass

    @abstractmethod
    def to_rag_samples(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        """
        Convert raw dataset into standard RAG format:
        {
            "question": str,
            "ground_truth": str,
            "contexts": List[str]  # list of document texts
        }
        """
        pass

    @abstractmethod
    def prepare_dataset(self, embedds_path: str, embeddings: BaseEmbeddings) -> List[Document]:
        """Prepare dataset into List[Documents] with the necessary meta."""
        pass


class WikiMultihopQADataset(BaseDataset):
    def load(self) -> None:
        self.data = pd.read_parquet(self.path)
        logger.info(f"Data from '{self.path}' successfully loaded")

    def _to_vector_store_samples(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        samples = []
        for _, row in df.iterrows():
            ctx_list = []
            for _, sentences in ast.literal_eval(row["context"]):
                ctx_list.append(" ".join(sentences))

            samples.append(
                {
                    "id": row["_id"],
                    "question": row["question"],
                    "ground_truth": row["answer"],
                    "contexts": ctx_list,
                }
            )
        return samples

    def prepare_dataset(self, embedds_path: str, embeddings: BaseEmbeddings) -> List[Document]:
        """Prepare dataset into List[Documents] with the necessary meta."""
        if os.path.exists(embedds_path):
            logger.info(f"Dataset '{self.path}' already embedded into '{embedds_path}'")
            return

        # prepare for embedding
        rag_samples = self._to_vector_store_samples(self.data)

        documents: List[Document] = []

        for sample in rag_samples:
            self.questions_answers.append({"question": sample["question"], "answer": sample["ground_truth"]})
            for ctx in sample["contexts"]:
                documents.append(
                    Document(page_content=ctx, meta={"id": sample["id"], "embedding": embeddings.embed_query(ctx)})
                )

        return documents
