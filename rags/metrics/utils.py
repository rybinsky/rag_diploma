import asyncio
import re
from enum import Enum
from typing import List, Type

from tqdm.asyncio import tqdm_asyncio

from rags import AsyncLangChainOpenAILLM

from .simple_prompt import SimplePydanticPrompt


class AnswerUnitMode(str, Enum):
    RAW = "raw"
    SENTENCES = "sentences"
    CLAIMS = "claims"


async def run_async_metric(
    prompt_class: Type[SimplePydanticPrompt], dataset: List, llm: AsyncLangChainOpenAILLM, semaphore_limit: int = 1
) -> List:
    """
    Generic async runner for any statement-level metric.
    Each sample в dataset должен быть Pydantic-моделью (например, QCA)
    """
    prompt = prompt_class()
    semaphore = asyncio.Semaphore(semaphore_limit)

    results: List = []

    async def run_one(sample) -> None:
        async with semaphore:
            result = await prompt.arun(llm=llm, input=sample)
            results.append(result)

    tasks = [run_one(sample) for sample in dataset]

    for f in tqdm_asyncio.as_completed(tasks, total=len(tasks), desc="Running metric"):
        await f
    print(results)
    return results


def split_into_sentences(text: str) -> List[str]:
    sentence_endings = re.compile(r"(?<=[.!?])\s+")
    sentences = sentence_endings.split(text)
    return [s.strip() for s in sentences if s.strip()]
