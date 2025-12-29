from typing import Any, Dict, List

from pydantic import BaseModel, Field

from rags import AsyncLangChainOpenAILLM

from .answer_units import AnswerUnitMode, extract_answer_units
from .claim_decomposition import DecompositionType
from .simple_prompt import SimplePydanticPrompt
from .utils import run_async_metric


class ContextRecallInput(BaseModel):
    reference_units: List[str] = Field(..., description="Reference facts or statements")
    response_units: List[str] = Field(..., description="Statements extracted from the answer")


class ContextRecallClassification(BaseModel):
    statement: str = Field(..., description="Reference statement")
    reason: str = Field(..., description="Why it can/cannot be attributed to the response")
    attributed: int = Field(..., description="1 if found in the response, 0 otherwise")


class ContextRecallOutput(BaseModel):
    output: List[ContextRecallClassification]


class ContextRecallPrompt(SimplePydanticPrompt):
    input_model = ContextRecallInput
    output_model = ContextRecallOutput

    instruction = """
    Given reference statements and extracted statements from the response,
    determine whether every reference statement is present or supported in any response statement.

    Use:
    - 1 if present/supported
    - 0 if not present

    Return ONLY valid JSON:
    {
        "output": [
            {"statement": "...", "reason": "...", "attributed": 0 or 1}
        ]
    }
    """.strip()

    examples: List[Any] = [
        (
            ContextRecallInput(
                reference_units=["Marie Curie discovered radium.", "Marie Curie won two Nobel Prizes."],
                response_units=["Marie Curie discovered radium and polonium."],
            ),
            ContextRecallOutput(
                output=[
                    ContextRecallClassification(
                        statement="Marie Curie discovered radium.", reason="Found in the response.", attributed=1
                    ),
                    ContextRecallClassification(
                        statement="Marie Curie won two Nobel Prizes.",
                        reason="Not mentioned in the response.",
                        attributed=0,
                    ),
                ]
            ),
        )
    ]


async def run_context_recall(
    dataset: List[Dict[str, Any]],
    llm: AsyncLangChainOpenAILLM,
    *,
    unit_mode: AnswerUnitMode = AnswerUnitMode.RAW,
    decomposition_type: DecompositionType = DecompositionType.HIGH_ATOMICITY_HIGH_COVERAGE,
    concurrency: int = 16,
    **kwargs,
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
    qa = "{user_input} - {reference}"
    reference_units_per_sample = await extract_answer_units(
        [{"response": qa.format(user_input=d["user_input"], reference=d["reference"])} for d in dataset],
        llm,
        unit_mode,
        decomposition_type,
    )
    print("REFERENCE UNITS: ", reference_units_per_sample)
    response_units_per_sample = await extract_answer_units(
        [{"response": d["response"]} for d in dataset], llm, unit_mode, decomposition_type
    )
    print("RESPONSE UNITS: ", response_units_per_sample)
    inputs: List[ContextRecallInput] = [
        ContextRecallInput(reference_units=refs, response_units=resps)
        for refs, resps in zip(reference_units_per_sample, response_units_per_sample)
    ]
    print("INPUTS: ", inputs)
    outputs: List[ContextRecallOutput] = await run_async_metric(ContextRecallPrompt, inputs, llm, concurrency)
    print("OUTPUTS: ", outputs)
    # scores: List[float] = [
    #     len({c.statement for c in out.output if c.attributed}) / len(refs) if refs else 0.0
    #     for out, refs in zip(outputs, reference_units_per_sample)
    # ]
    # идём по каждому примеру и его reference units

    scores = []
    for out, refs in zip(outputs, reference_units_per_sample):
        if not refs:
            # если нет reference, ставим 0
            score = 0.0
            scores.append(score)
            print("No reference units, score = 0.0")
            continue

        # собираем все statement из output, которые атрибутированы
        attributed_statements = {c.statement for c in out.output if c.attributed}
        print(f"Reference units: {refs}")
        print(f"Attributed statements in output: {attributed_statements}")

        # считаем долю найденных reference
        score = len(attributed_statements) / len(refs)
        print(f"Score for this example: {score}")

        scores.append(score)
    print(scores)
    return sum(scores) / len(scores)
