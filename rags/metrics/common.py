import asyncio
import json
import re
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Type

from pydantic import BaseModel, Field
from tqdm.asyncio import tqdm_asyncio

from rags import AsyncLangChainOpenAILLM


class AnswerUnitMode(str, Enum):
    RAW = "raw"
    SENTENCES = "sentences"
    CLAIMS = "claims"


class BaseIOModel(BaseModel):
    id: Optional[str] = Field(default=None, title="Number in dataset for saving order", exclude=True)


class ContextClassification(BaseModel):
    statement: str = Field(..., description="Reference statement")
    reason: str = Field(..., description="Why it can/cannot be attributed to the response")
    attributed: int = Field(..., description="1 if found in the response, 0 otherwise")


class SimplePydanticPrompt:
    input_model: type[BaseIOModel]
    output_model: type[BaseIOModel]
    instruction: str = ""
    examples: List[Tuple[BaseIOModel, BaseIOModel]]

    async def arun(self, llm: AsyncLangChainOpenAILLM, input: BaseIOModel) -> BaseIOModel:
        prompt = (
            self.instruction.strip()
            + "\n\n"
            + "\n\n".join(
                f"Example input:\n{ex_input.model_dump_json()}\nExample output:\n{ex_output.model_dump_json()}"
                for ex_input, ex_output in self.examples
            )
            + ("\n\nInput:\n" + input.model_dump_json())
        )
        # print("PROMPT:\n")
        # print(prompt)
        raw: str = await llm._acall(prompt)
        # print("RAW->> ", raw, "  <--- END RAW")
        json_part = raw[raw.find("{") : raw.rfind("}") + 1]
        # print(json_part)
        try:
            data: Dict[str, Any] = json.loads(json_part)
        except json.JSONDecodeError:
            data = {"output": []}
        # print(data)
        if "output" not in data:
            data["output"] = []
        # print("END\n")
        if hasattr(input, "id"):
            data["id"] = input.id
        # safe return
        try:
            return self.output_model.model_validate(data)
        except Exception as e:
            data["output"] = []
            return self.output_model.model_validate(data)


async def run_async_metric(
    prompt_class: Type[SimplePydanticPrompt], dataset: List, llm: AsyncLangChainOpenAILLM, concurrency: int = 16
) -> List:
    """
    Generic async runner for any statement-level metric.
    Each sample в dataset должен быть Pydantic-моделью (например, QCA)
    """
    prompt = prompt_class()
    semaphore = asyncio.Semaphore(concurrency)

    results: List = []

    async def run_one(sample) -> None:
        async with semaphore:
            result = await prompt.arun(llm=llm, input=sample)
            results.append(result)

    tasks = [run_one(sample) for sample in dataset]

    for f in tqdm_asyncio.as_completed(tasks, total=len(tasks), desc="Running metric"):
        await f

    return sorted(results, key=lambda x: x.id)


def split_into_sentences(text: str) -> List[str]:
    sentence_endings = re.compile(r"(?<=[.!?])\s+")
    sentences = sentence_endings.split(text)
    return [s.strip() for s in sentences if s.strip()]
