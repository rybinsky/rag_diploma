import logging
from abc import ABC, abstractmethod
from typing import List

import numpy as np
from langchain_core.embeddings import Embeddings
from openai import APITimeoutError, OpenAI
from transformers import AutoTokenizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("embeddings")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("openai").setLevel(logging.WARNING)


def sanitize_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    return text.encode("utf-8", errors="ignore").decode("utf-8", errors="ignore")


class BaseEmbeddings(Embeddings, ABC):
    @abstractmethod
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        pass

    @abstractmethod
    def embed_query(self, text: str) -> List[float]:
        pass


class OpenAIEmbeddings(BaseEmbeddings):
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model_name: str,
        max_tokens: int = 500,
        timeout_sec: int = 20,
    ) -> None:
        super().__init__()

        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model_name = model_name
        self.max_tokens = max_tokens
        self.timeout_sec = timeout_sec
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

    def _count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def _chunk_text(self, text: str) -> List[str]:
        tokens = self.tokenizer.encode(text, add_special_tokens=False)
        chunks = []

        for i in range(0, len(tokens), self.max_tokens):
            chunk_tokens = tokens[i : i + self.max_tokens]
            chunk_text = sanitize_text(self.tokenizer.decode(chunk_tokens))
            chunks.append(chunk_text)

        return chunks

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        all_embeddings: List[List[float]] = []

        for text in texts:
            text = sanitize_text(text)

            if not text.strip():
                continue

            token_count = self._count_tokens(text)

            try:
                if token_count <= self.max_tokens:
                    response = self.client.embeddings.create(
                        model=self.model_name,
                        input=text,
                    )
                    all_embeddings.append(response.data[0].embedding)
                else:
                    chunks = self._chunk_text(text)
                    logger.info(f"Текст разбит на {len(chunks)} чанков")

                    chunk_embeddings = self.embed_documents(chunks)
                    pooled = self._mean_pool(chunk_embeddings)
                    all_embeddings.append(pooled)

            except APITimeoutError:
                logger.error(f"Тайм-аут запроса после {self.timeout_sec} секунд.")
            except Exception as e:
                logger.error(f"Ошибка при запросе к API: {e}", exc_info=True)

        return all_embeddings

    def embed_query(self, text: str) -> List[float]:
        embeddings = self.embed_documents([text])
        return embeddings[0] if embeddings else []

    @staticmethod
    def _mean_pool(vectors: List[List[float]]) -> List[float]:
        return np.mean(np.array(vectors), axis=0).tolist()
