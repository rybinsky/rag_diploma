import asyncio
from typing import List

from tqdm.asyncio import tqdm_asyncio


async def run_async_metric(prompt_class, dataset: List, llm, semaphore_limit: int = 5):
    """
    Generic async runner for any statement-level metric.
    Each sample в dataset должен быть Pydantic-моделью (например, QCA)
    """
    prompt = prompt_class()
    semaphore = asyncio.Semaphore(semaphore_limit)

    results: List = []

    async def run_one(sample):
        async with semaphore:
            result = await prompt.arun(llm=llm, input=sample)
            results.append(result)

    tasks = [run_one(sample) for sample in dataset]

    for f in tqdm_asyncio.as_completed(tasks, total=len(tasks), desc="Running metric"):
        await f

    return results
