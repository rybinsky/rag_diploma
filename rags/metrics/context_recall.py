import json
from typing import Any, Dict, List

from pydantic import BaseModel, Field

from .qca import QCA, SimplePydanticPrompt, to_qca
from .utils import run_async_metric


class ContextRecallClassification(BaseModel):
    statement: str = Field(..., description="Sentence from the answer")
    reason: str = Field(..., description="Why it can/cannot be attributed to the context")
    attributed: int = Field(..., description="1 if attributable, 0 if not")


class ContextRecallClassifications(BaseModel):
    classifications: List[ContextRecallClassification]


class ContextRecallPrompt(SimplePydanticPrompt):
    input_model = QCA
    output_model = ContextRecallClassifications
    instruction: str = (
        "Given a context and an answer, analyze each sentence in the answer "
        "and classify if it can be attributed to the context.\n"
        "Use 1 if it can be attributed, 0 if not. Return ONLY JSON in the following format:\n"
        '{"classifications": [{"statement": "...", "reason": "...", "attributed": 0 or 1}]}\n'
        "Do not add any extra text outside the JSON."
    )

    examples: List[Any] = [
        (
            QCA(
                question="Tell me about Albert Einstein",
                context="Albert Einstein (1879-1955) was a German-born physicist. He developed the theory of relativity.",
                answer="Albert Einstein was a German-born physicist. He developed the theory of relativity. He won the 1921 Nobel Prize.",
            ),
            ContextRecallClassifications(
                classifications=[
                    ContextRecallClassification(
                        statement="Albert Einstein was a German-born physicist.",
                        reason="This sentence is explicitly mentioned in the context.",
                        attributed=1,
                    ),
                    ContextRecallClassification(
                        statement="He developed the theory of relativity.",
                        reason="Explicitly present in the context.",
                        attributed=1,
                    ),
                    ContextRecallClassification(
                        statement="He won the 1921 Nobel Prize.", reason="Not mentioned in the context.", attributed=0
                    ),
                ]
            ),
        )
    ]


async def run_context_recall(dataset: List[Dict[str, Any]], llm: Any) -> float:
    """
    Преобразует dataset в QCA и вычисляет ContextRecall.
    Возвращает усреднённый score float.
    """
    input_models: List[QCA] = [to_qca(sample) for sample in dataset]
    results: List[ContextRecallClassifications] = await run_async_metric(ContextRecallPrompt, input_models, llm)

    out: List[Dict[str, Any]] = []
    for sample, r in zip(dataset, results):
        score: float = sum(c.attributed for c in r.classifications) / max(len(r.classifications), 1)
        out.append({"context_recall": score, "classifications": r.classifications})

    average_score: float = sum(r["context_recall"] for r in out) / len(out)
    return average_score
