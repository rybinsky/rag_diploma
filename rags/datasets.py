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
    def extract_documents(self, df: pd.DataFrame) -> List[str]:
        """
        Extract corpus documents for building a vector store.
        """
        pass

    @abstractmethod
    def embed(self, embedds_path: str) -> None:
        """Embed dataset accordict to it's format."""
        pass


class WikiMultihopQADataset(BaseDataset):
    def __init__(self, path: str) -> None:
        self.path = path
        self.data: Optional[pd.DataFrame] = None

    def load(self) -> None:
        self.data = pd.read_parquet(self.path)
        logger.info(f"Data from '{self.path}' successfully loaded")

    def extract_documents(self, df: pd.DataFrame) -> List[str]:
        docs = []
        for ctx_raw in df["context"]:
            ctx = ast.literal_eval(ctx_raw)
            for _, sentences in ctx:
                content = " ".join(sentences)
                docs.append(content)
        return docs

    def _to_rag_samples(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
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
        rag_samples = self._to_rag_samples(self.data)

        documents: List[Document] = []

        for sample in rag_samples:
            pass
