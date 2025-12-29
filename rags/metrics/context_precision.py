from typing import Any, Dict, List

from pydantic import BaseModel, Field

from rags import AsyncLangChainOpenAILLM

from .answer_units import AnswerUnitMode, extract_answer_units
from .claim_decomposition import DecompositionType
from .simple_prompt import SimplePydanticPrompt
from .utils import run_async_metric


class ContextPrecisionInput(BaseModel):
    question: str = Field(..., description="Original user question")
    context: str = Field(..., description="Retrieved context passages")
    statements: List[str] = Field(..., description="Statements extracted from the answer")


class ContextPrecisionClassification(BaseModel):
    statement: str = Field(..., description="Sentence from the answer")
    reason: str = Field(..., description="Why it can/cannot be attributed to the context")
    attributed: int = Field(..., description="1 if supported by context, 0 otherwise")


class ContextPrecisionOutput(BaseModel):
    output: List[ContextPrecisionClassification]


class ContextPrecisionPrompt(SimplePydanticPrompt):
    input_model = ContextPrecisionInput
    output_model = ContextPrecisionOutput

    instruction = """
    Given a question, a context, and a list of statements,
    determine whether each statement is supported by the context.

    Use:
    - 1 if supported
    - 0 if not supported

    Return ONLY valid JSON:
    {
        "output": [
            {"statement": "...", "reason": "...", "attributed": 0 or 1}
        ]
    }
    """.strip()

    examples: List[Any] = [
        (
            ContextPrecisionInput(
                question="Who won the 2022 ICC Men's T20 World Cup?",
                context=(
                    "The 2022 ICC Men's T20 World Cup was held in Australia. "
                    "England defeated Pakistan in the final to win their second title."
                ),
                statements=[
                    "England won the 2022 ICC Men's T20 World Cup.",
                    "The tournament was held in India.",
                ],
            ),
            ContextPrecisionOutput(
                output=[
                    ContextPrecisionClassification(
                        statement="England won the 2022 ICC Men's T20 World Cup.",
                        reason=(
                            "The context explicitly states that England defeated Pakistan "
                            "in the final to win the tournament."
                        ),
                        attributed=1,
                    ),
                    ContextPrecisionClassification(
                        statement="The tournament was held in India.",
                        reason=("The context says the tournament was held in Australia, " "not India."),
                        attributed=0,
                    ),
                ]
            ),
        )
    ]


async def run_context_precision(
    dataset: List[Dict[str, Any]],
    llm: AsyncLangChainOpenAILLM,
    *,
    unit_mode: AnswerUnitMode = AnswerUnitMode.RAW,
    decomposition_type: DecompositionType = (DecompositionType.HIGH_ATOMICITY_HIGH_COVERAGE),
    concurrency: int = 16,
    **kwargs
) -> float:
    """
    dataset item:
    {
        "user_input": str,
        "retrieved_contexts": List[str],
        "response": str,
        "reference": str
    }
    """

    units_per_sample = await extract_answer_units(
        dataset,
        llm,
        unit_mode,
        decomposition_type,
    )

    inputs: List[ContextPrecisionInput] = [
        ContextPrecisionInput(
            question=d["user_input"],
            context="\n".join(d["retrieved_contexts"]),
            statements=units,
        )
        for d, units in zip(dataset, units_per_sample)
    ]

    outputs: List[ContextPrecisionOutput] = await run_async_metric(ContextPrecisionPrompt, inputs, llm, concurrency)

    scores: List[float] = [
        (sum(c.attributed for c in out.output) / len(out.output) if out.output else 0.0) for out in outputs
    ]

    return sum(scores) / len(scores)
