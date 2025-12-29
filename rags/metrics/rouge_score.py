from typing import Any, Dict, List

from pydantic import BaseModel, Field
from rouge_score import rouge_scorer

from .common import BaseIOModel, SimplePydanticPrompt, run_async_metric


class RougeInput(BaseIOModel):
    reference: str = Field(..., description="Reference text")
    hypothesis: str = Field(..., description="Generated text to compare with reference")


class RougeClassification(BaseModel):
    reference: str = Field(..., description="Reference text")
    hypothesis: str = Field(..., description="Generated text")
    rouge_score: float = Field(..., description="ROUGE score for this sample")


class RougeOutput(BaseIOModel):
    output: List[RougeClassification]


class RougePrompt(SimplePydanticPrompt):
    input_model = RougeInput
    output_model = RougeOutput

    instruction = """
    Given a reference text and a hypothesis text, calculate the ROUGE score
    (can be ROUGE-L or ROUGE-N depending on configuration).
    
    Return ONLY valid JSON:
    {
        "output": [
            {"reference": "...", "hypothesis": "...", "rouge_score": float}
        ]
    }
    """.strip()

    examples: List[Any] = [
        (
            RougeInput(
                reference="The quick brown fox jumps over the lazy dog", hypothesis="A quick brown fox jumps over a dog"
            ),
            RougeOutput(
                output=[
                    RougeClassification(
                        reference="The quick brown fox jumps over the lazy dog",
                        hypothesis="A quick brown fox jumps over a dog",
                        rouge_score=0.824,
                    )
                ]
            ),
        )
    ]


async def run_rouge(
    dataset: List[Dict[str, Any]],
    *,
    rouge_type: str = "rougeL",  # поддерживаем 'rougeL', 'rouge1', 'rouge2'
    use_stemmer: bool = True,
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
    scorer = rouge_scorer.RougeScorer([rouge_type], use_stemmer=use_stemmer)

    scores: List[float] = []
    for item in dataset:
        score = scorer.score(item["reference"], item["response"])[rouge_type].fmeasure
        scores.append(score)

    return sum(scores) / len(scores) if scores else 0.0
