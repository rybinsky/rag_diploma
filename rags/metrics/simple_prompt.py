import json
import re
from typing import Any, Dict, List, Tuple

from pydantic import BaseModel

from rags import AsyncLangChainOpenAILLM


class SimplePydanticPrompt:
    input_model: type[BaseModel]
    output_model: type[BaseModel]
    instruction: str = ""
    examples: List[Tuple[BaseModel, BaseModel]]

    async def arun(self, llm: AsyncLangChainOpenAILLM, input: BaseModel) -> BaseModel:
        prompt = (
            self.instruction.strip()
            + "\n\n"
            + "\n\n".join(
                f"Example input:\n{ex_input.model_dump_json()}\nExample output:\n{ex_output.model_dump_json()}"
                for ex_input, ex_output in self.examples
            )
            + ("\n\nInput:\n" + input.model_dump_json())
        )
        print(prompt)
        raw: str = await llm._acall(prompt)
        print("RAW: ", raw)
        raw_clean = raw.strip()
        raw_clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_clean, flags=re.DOTALL)
        try:
            data: Dict[str, Any] = json.loads(raw_clean)
        except json.JSONDecodeError:
            data = {"output": []}

        if "output" not in data:
            data["output"] = []

        return self.output_model.model_validate(data)
