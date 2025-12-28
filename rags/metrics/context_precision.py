import json
from typing import Any, Dict, List

from pydantic import BaseModel, Field

from .qca import QCA, to_qca
from .utils import run_async_metric


class SimplePydanticPrompt:
    input_model: BaseModel = None
    output_model: BaseModel = None
    instruction: str = ""

    async def arun(self, llm: Any, input: BaseModel) -> BaseModel:
        """
        input: Pydantic модель
        llm: AsyncLangChainOpenAILLM
        """
        prompt_text: str = self.instruction + "\n\n" + input.json()
        raw_output: str = await llm._acall(prompt_text)

        try:
            data: Dict[str, Any] = json.loads(raw_output)
        except json.JSONDecodeError:
            data = {"classifications": []}

        if "classifications" not in data:
            data["classifications"] = []

        return self.output_model.model_validate(data)


class ContextPrecisionClassification(BaseModel):
    statement: str = Field(..., description="Sentence from the answer")
    reason: str = Field(..., description="Why context is useful or not")
    attributed: int = Field(..., description="1 if context useful, 0 otherwise")


class ContextPrecisionClassifications(BaseModel):
    classifications: List[ContextPrecisionClassification]


class ContextPrecisionPrompt(SimplePydanticPrompt):
    input_model = QCA
    output_model = ContextPrecisionClassifications
    instruction: str = (
        "Given a question, answer, and context, verify if each sentence in the answer "
        "was useful in deriving the answer from the context.\n"
        "Use 1 if useful, 0 if not. Return ONLY JSON in the following format:\n"
        '{"classifications": [{"statement": "...", "reason": "...", "attributed": 0 or 1}]}\n'
        "Do not add any extra text outside the JSON."
    )

    examples: List[Any] = [
        (
            QCA(
                question="Who won the 2020 ICC World Cup?",
                context="The 2022 ICC Men's T20 World Cup was held in Australia. "
                "England defeated Pakistan in the final.",
                answer="England won the 2022 ICC Men's T20 World Cup.",
            ),
            ContextPrecisionClassifications(
                classifications=[
                    ContextPrecisionClassification(
                        statement="England won the 2022 ICC Men's T20 World Cup.",
                        reason="The context clearly mentions England winning the tournament.",
                        attributed=1,
                    )
                ]
            ),
        )
    ]


async def run_context_precision(dataset: List[Dict[str, Any]], llm: Any) -> List[Dict[str, Any]]:
    """
    Преобразует dataset в QCA и вычисляет ContextPrecision.
    Возвращает список dict с полями:
      - context_precision: float
      - classifications: List[ContextPrecisionClassification]
    """
    input_models: List[QCA] = [to_qca(sample) for sample in dataset]
    results: List[ContextPrecisionClassifications] = await run_async_metric(ContextPrecisionPrompt, input_models, llm)

    out: List[Dict[str, Any]] = []
    for sample, r in zip(dataset, results):
        score: float = sum(c.attributed for c in r.classifications) / max(len(r.classifications), 1)
        out.append({"context_precision": score, "classifications": r.classifications})
    metric = sum(r["context_precision"] for r in out) / len(out)
    return metric
