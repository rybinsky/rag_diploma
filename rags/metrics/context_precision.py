from typing import Any, Dict, List

from pydantic import BaseModel, Field

from rags import AsyncLangChainOpenAILLM

from .answer_units import AnswerUnitMode, extract_answer_units
from .claim_decomposition import DecompositionType
from .common import BaseIOModel, ContextClassification, SimplePydanticPrompt, run_async_metric


class ContextPrecisionInput(BaseIOModel):
    context: str = Field(..., description="Retrieved context passages")
    ground_truth: List[str] = Field(..., description="Statements extracted from the ground truth answer")


class ContextPrecisionIOutput(BaseIOModel):
    output: List[ContextClassification]


class ContextPrecisionIPrompt(SimplePydanticPrompt):
    input_model = ContextPrecisionInput
    output_model = ContextPrecisionIOutput

    instruction = """
    Given a context, and a list of ground truth statements,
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
                context=(
                    "The 2022 ICC Men's T20 World Cup was held in Australia. "
                    "England defeated Pakistan in the final to win their second title."
                ),
                ground_truth=[
                    "England won the 2022 ICC Men's T20 World Cup.",
                    "The tournament was held in India.",
                ],
            ),
            ContextPrecisionIOutput(
                output=[
                    ContextClassification(
                        statement="England won the 2022 ICC Men's T20 World Cup.",
                        reason=(
                            "The context explicitly states that England defeated Pakistan "
                            "in the final to win the tournament."
                        ),
                        attributed=1,
                    ),
                    ContextClassification(
                        statement="The tournament was held in India.",
                        reason=("The context says the tournament was held in Australia, not India."),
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
        "id": str
        "user_input": str,
        "retrieved_contexts": List[str],
        "response": str,
        "reference": str
    }
    """
    dataset = sorted(dataset, key=lambda x: x["id"])
    qa = "{user_input} - {reference}"
    units_per_sample = await extract_answer_units(
        [{"response": qa.format(user_input=d["user_input"], reference=d["reference"]), "id": d["id"]} for d in dataset],
        llm,
        unit_mode,
        decomposition_type,
    )

    inputs: List[ContextPrecisionInput] = [
        ContextPrecisionInput(context="\n".join(d["retrieved_contexts"]), ground_truth=units.output, id=d["id"])
        for d, units in zip(dataset, units_per_sample)
    ]
    # print("INPUTS: ", inputs)
    outputs: List[ContextPrecisionIOutput] = await run_async_metric(ContextPrecisionIPrompt, inputs, llm, concurrency)
    # print("OUTPUTS: ", outputs)
    scores: List[float] = [
        (sum(c.attributed for c in out.output) / len(out.output) if out.output else 0.0) for out in outputs
    ]
    # print(scores)
    return sum(scores) / len(scores)
