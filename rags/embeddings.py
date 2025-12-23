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

        # ✅ HuggingFace tokenizer (ВАЖНО)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

    # =========================
    # Token utils
    # =========================

    def _count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def _chunk_text(self, text: str) -> List[str]:
        """
        Чанкаем строго по токенам модели
        """
        tokens = self.tokenizer.encode(text, add_special_tokens=False)
        chunks = []

        for i in range(0, len(tokens), self.max_tokens):
            chunk_tokens = tokens[i : i + self.max_tokens]
            chunk_text = self.tokenizer.decode(chunk_tokens)
            chunks.append(chunk_text)

        return chunks

    # =========================
    # Embeddings
    # =========================

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []

        try:
            response = self.client.embeddings.create(
                model=self.model_name,
                input=texts,
            )
            return [item.embedding for item in response.data]

        except APITimeoutError:
            logger.error(f"Тайм-аут запроса после {self.timeout_sec} секунд.")
            return []

        except Exception as e:
            logger.error(f"Ошибка при запросе к API: {e}", exc_info=True)
            return []

    def embed_query(self, text: str) -> List[float]:
        """
        - ≤512 токенов → обычный embedding
        - >512 → chunk + mean pooling
        """
        if not text.strip():
            return []

        token_count = self._count_tokens(text)

        # 🔹 Короткий текст
        if token_count <= self.max_tokens:
            embeddings = self.embed_documents([text])
            return embeddings[0] if embeddings else []

        # 🔹 Длинный текст
        chunks = self._chunk_text(text)
        logger.info(f"BGE: текст разбит на {len(chunks)} чанков")

        chunk_embeddings = self.embed_documents(chunks)

        if not chunk_embeddings:
            return []

        return self._mean_pool(chunk_embeddings)

    @staticmethod
    def _mean_pool(vectors: List[List[float]]) -> List[float]:
        """
        Усреднение эмбеддингов (best practice для BGE)
        """
        return np.mean(np.array(vectors), axis=0).tolist()
