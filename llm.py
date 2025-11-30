from abc import ABC, abstractmethod
from typing import Any
import logging

from openai import APITimeoutError, OpenAI


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("llm_provider")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("openai").setLevel(logging.WARNING)


class BaseLLMProvider(ABC):

    def __init__(self, **kwargs) -> None:
        self.model = self._initialize(**kwargs)
    
    @abstractmethod
    def _initialize(self, **kwargs) -> Any:
        pass
    
    @abstractmethod
    def invoke(self, prompt: str, **generation_params) -> str:
        pass
    

class OpenAILLMProvider(ABC):

    def __init__(self, *, model_name: str, base_url: str, api_key: str, timeout_sec: int, reasoning: bool) -> None:
        self.model_name = model_name
        self.timeout_sec = timeout_sec
        self.reasoning = reasoning
        self.model = self._initialize(base_url, api_key)
    
    @abstractmethod
    def _initialize(self, base_url: str, api_key: str) -> OpenAI:
        model = OpenAI(base_url=base_url, api_key=api_key)
        return model
    
    @abstractmethod
    def invoke(self, prompt: str, **params) -> str | None:
        content_messages = [
            {"type": "text", "text": prompt},
        ]
        request_params = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": ""},
                {"role": "user", "content": content_messages},
            ],
            **params,
            "extra_body": {"chat_template_kwargs": {"enable_thinking": self.reasoning}},
        }
        try:
            response = self.model.chat.completions.create(**request_params)
            return response.choices[0].message.content
        except APITimeoutError:
            logging.error(f"Тайм-аут запроса после {self.timeout_sec} секунд.")
            return None
        except Exception as e:
            logging.error(f"Ошибка при запросе к API: {e}", exc_info=True)
            return None
    
    
    