from enum import Enum
from typing import Any, Dict, List

from rags import AsyncLangChainOpenAILLM

from .claim_decomposition import (
    ClaimDecompositionInput,
    ClaimDecompositionOutput,
    DecompositionType,
    run_claim_decomposition,
)
from .common import split_into_sentences


class AnswerUnitMode(str, Enum):
    RAW = "raw"
    SENTENCES = "sentences"
    CLAIMS = "claims"


async def extract_answer_units(
    dataset: List[Dict[str, Any]],
    llm: AsyncLangChainOpenAILLM,
    unit_mode: AnswerUnitMode,
    decomposition_type: DecompositionType,
) -> List[ClaimDecompositionOutput]:
    """
    Возвращает List[List[str]] — units для каждого sample
    """

    if unit_mode == AnswerUnitMode.RAW:
        units = [ClaimDecompositionOutput(id=d["id"], output=[d["response"]]) for d in dataset]
        return units

    if unit_mode == AnswerUnitMode.SENTENCES:
        units = [ClaimDecompositionOutput(id=d["id"], output=split_into_sentences(d["response"])) for d in dataset]
        return units

    if unit_mode == AnswerUnitMode.CLAIMS:
        inputs = [ClaimDecompositionInput(id=d["id"], response=d["response"]) for d in dataset]
        return await run_claim_decomposition(
            inputs,
            llm,
            decomposition_type=decomposition_type,
        )

    raise ValueError(f"Unknown AnswerUnitMode: {unit_mode}")
