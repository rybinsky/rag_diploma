import json
from typing import Any, Dict

from pydantic import BaseModel


class QCA(BaseModel):
    question: str
    context: str
    answer: str


def to_qca(sample: Dict) -> QCA:
    """
    Преобразует ragas-style dict sample в QCA
    """
    return QCA(
        question=sample["user_input"], context="\n\n".join(sample["retrieved_contexts"]), answer=sample["response"]
    )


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
