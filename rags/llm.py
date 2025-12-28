import asyncio
import logging
from typing import Optional

from langchain_core.language_models import LLM
from openai import APITimeoutError, AsyncOpenAI, OpenAI
from pydantic import Field

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("llm_provider")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("openai").setLevel(logging.WARNING)


class LangChainOpenAILLM(LLM):
    model_name: str = Field(...)
    base_url: str = Field(...)
    api_key: str = Field(...)
    timeout_sec: int = Field(20)
    reasoning: bool = Field(False)

    client: Optional[OpenAI] = None

    def model_post_init(self, __context) -> None:
        self.client = OpenAI(base_url=self.base_url, api_key=self.api_key)

    def _call(self, prompt: str, *args, **kwargs) -> str:
        request_params = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": ""},
                {"role": "user", "content": [{"type": "text", "text": prompt}]},
            ],
            "extra_body": {"chat_template_kwargs": {"enable_thinking": self.reasoning}},
            "temperature": 0.0,
            **kwargs,
        }

        try:
            response = self.client.chat.completions.create(**request_params)
            return response.choices[0].message.content or ""

        except APITimeoutError:
            logger.error(f"Тайм-аут запроса после {self.timeout_sec} секунд.")
            return ""

        except Exception as e:
            logger.error(f"Ошибка при запросе к API: {e}", exc_info=True)
            return ""

    @property
    def _llm_type(self) -> str:
        return "custom_openai_like"


class AsyncLangChainOpenAILLM(LLM):
    model_name: str = Field(...)
    base_url: str = Field(...)
    api_key: str = Field(...)
    timeout_sec: int = Field(30)
    reasoning: bool = Field(False)

    client: Optional[AsyncOpenAI] = None

    def model_post_init(self, __context) -> None:
        self.client = AsyncOpenAI(
            base_url=self.base_url,
            api_key=self.api_key,
            timeout=self.timeout_sec,
        )

    async def _acall(self, prompt: str, **kwargs) -> str:
        try:
            response = await self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": ""},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
                extra_body={"chat_template_kwargs": {"enable_thinking": self.reasoning}},
            )
            return response.choices[0].message.content or ""

        except Exception as e:
            logger.error(f"LLM error: {e}", exc_info=True)
            return ""

    def _call(self, prompt: str, **kwargs) -> str:
        return asyncio.run(self._acall(prompt, **kwargs))

    @property
    def _llm_type(self) -> str:
        return "custom_openai_like_async"
