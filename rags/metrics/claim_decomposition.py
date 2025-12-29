from enum import Enum
from typing import Any, Dict, List, Tuple

from pydantic import BaseModel, Field

from rags import AsyncLangChainOpenAILLM

from .simple_prompt import SimplePydanticPrompt
from .utils import run_async_metric


class ClaimDecompositionInput(BaseModel):
    response: str = Field(..., title="Response")
    id: int = Field(default=0, title="Number in dataset for saving order", exclude=True)


class ClaimDecompositionOutput(BaseModel):
    output: List[str] = Field(..., title="Decomposed Claims")
    id: int = Field(default=0, title="Number in dataset for saving order")


class DecompositionType(str, Enum):
    LOW_ATOMICITY_LOW_COVERAGE = "low_atomicity_low_coverage"
    LOW_ATOMICITY_HIGH_COVERAGE = "low_atomicity_high_coverage"
    HIGH_ATOMICITY_LOW_COVERAGE = "high_atomicity_low_coverage"
    HIGH_ATOMICITY_HIGH_COVERAGE = "high_atomicity_high_coverage"


example1_input = ClaimDecompositionInput(
    response="Charles Babbage was a French mathematician, philosopher, and food critic."
)

example2_input = ClaimDecompositionInput(
    response=(
        "Albert Einstein was a German theoretical physicist. "
        "He developed the theory of relativity and also contributed "
        "to the development of quantum mechanics."
    )
)

claim_decomposition_examples: dict[
    DecompositionType, List[Tuple[ClaimDecompositionInput, ClaimDecompositionOutput]]
] = {
    DecompositionType.LOW_ATOMICITY_LOW_COVERAGE: [
        (
            example1_input,
            ClaimDecompositionOutput(output=["Charles Babbage was a mathematician and philosopher."]),
        ),
        (
            example2_input,
            ClaimDecompositionOutput(
                output=[
                    "Albert Einstein was a German physicist.",
                    "Albert Einstein developed relativity and contributed to quantum mechanics.",
                ]
            ),
        ),
    ],
    DecompositionType.LOW_ATOMICITY_HIGH_COVERAGE: [
        (
            example1_input,
            ClaimDecompositionOutput(
                output=["Charles Babbage was a French mathematician, philosopher, and food critic."]
            ),
        ),
        (
            example2_input,
            ClaimDecompositionOutput(
                output=[
                    "Albert Einstein was a German theoretical physicist.",
                    "Albert Einstein developed the theory of relativity and also contributed to the development of quantum mechanics.",
                ]
            ),
        ),
    ],
    DecompositionType.HIGH_ATOMICITY_LOW_COVERAGE: [
        (
            example1_input,
            ClaimDecompositionOutput(
                output=[
                    "Charles Babbage was a mathematician.",
                    "Charles Babbage was a philosopher.",
                ]
            ),
        ),
        (
            example2_input,
            ClaimDecompositionOutput(
                output=[
                    "Albert Einstein was a German theoretical physicist.",
                    "Albert Einstein developed the theory of relativity.",
                ]
            ),
        ),
    ],
    DecompositionType.HIGH_ATOMICITY_HIGH_COVERAGE: [
        (
            example1_input,
            ClaimDecompositionOutput(
                output=[
                    "Charles Babbage was a mathematician.",
                    "Charles Babbage was a philosopher.",
                    "Charles Babbage was a food critic.",
                    "Charles Babbage was French.",
                ]
            ),
        ),
        (
            example2_input,
            ClaimDecompositionOutput(
                output=[
                    "Albert Einstein was a German theoretical physicist.",
                    "Albert Einstein developed the theory of relativity.",
                    "Albert Einstein contributed to the development of quantum mechanics.",
                ]
            ),
        ),
    ],
}


class ClaimDecompositionPrompt(SimplePydanticPrompt):
    instruction = """
    Decompose and break down each of the input sentences (and any given information) into one or more standalone factual claims.
    Each claim must be independently verifiable.
    Claim all information from given sentences.
    If the sentence is a specific entity, then use it as complete claim.
    Do NOT hallucinate or add external information.
    Follow the level of atomicity and coverage shown in the examples.
    Return ONLY valid JSON and no more words:
    {
        "output": []
    }
    """

    input_model = ClaimDecompositionInput
    output_model = ClaimDecompositionOutput

    def __init__(self, decomposition_type: DecompositionType):
        super().__init__()
        self.examples = claim_decomposition_examples[decomposition_type]


async def run_claim_decomposition(
    responses: List[Tuple[int, str]],
    llm: AsyncLangChainOpenAILLM,
    decomposition_type: DecompositionType = DecompositionType.HIGH_ATOMICITY_HIGH_COVERAGE,
) -> List[List[str]]:
    inputs = [ClaimDecompositionInput(id=i, response=r) for i, r in responses]

    class _Prompt(ClaimDecompositionPrompt):
        def __init__(self):
            super().__init__(decomposition_type)

    outputs: List[ClaimDecompositionOutput] = await run_async_metric(_Prompt, inputs, llm)
    sorted_outputs = sorted(outputs, key=lambda x: x.id)
    return [o.output for o in sorted_outputs]
