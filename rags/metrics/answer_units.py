from enum import Enum
from typing import Any, Dict, List

from rags import AsyncLangChainOpenAILLM

from .claim_decomposition import DecompositionType, run_claim_decomposition
from .utils import split_into_sentences


class AnswerUnitMode(str, Enum):
    RAW = "raw"
    SENTENCES = "sentences"
    CLAIMS = "claims"


async def extract_answer_units(
    dataset: List[Dict[str, Any]],
    llm: AsyncLangChainOpenAILLM,
    unit_mode: AnswerUnitMode,
    decomposition_type: DecompositionType,
) -> List[List[str]]:
    """
    Возвращает List[List[str]] — units для каждого sample
    """

    if unit_mode == AnswerUnitMode.RAW:
        return [[d["response"]] for d in dataset]

    if unit_mode == AnswerUnitMode.SENTENCES:
        return [split_into_sentences(d["response"]) for d in dataset]

    if unit_mode == AnswerUnitMode.CLAIMS:
        responses = [(i, d["response"]) for i, d in enumerate(dataset)]
        return await run_claim_decomposition(
            responses,
            llm,
            decomposition_type=decomposition_type,
        )

    raise ValueError(f"Unknown AnswerUnitMode: {unit_mode}")
