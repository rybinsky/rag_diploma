from abc import ABC, abstractmethod

from langchain_core.embeddings import Embeddings
from openai import OpenAI, APITimeoutError
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("embeddings")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("openai").setLevel(logging.WARNING)


class BaseEmbeddings(Embeddings, ABC):
    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        pass

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        pass


class OpenAIEmbeddings(BaseEmbeddings):
    def __init__(self, *, base_url: str, api_key: str, model_name: str, timeout_sec: int = 20) -> None:
        super().__init__()
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model_name = model_name
        self.timeout_sec = timeout_sec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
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

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]
