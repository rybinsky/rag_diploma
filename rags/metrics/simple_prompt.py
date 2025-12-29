import json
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
        # print("PROMPT:\n")
        # print(prompt)
        raw: str = await llm._acall(prompt)
        # print("RAW->> ", raw, "  <--- END RAW")
        json_part = raw[raw.find("{") : raw.rfind("}") + 1]
        # print(json_part)
        try:
            data: Dict[str, Any] = json.loads(json_part)
        except json.JSONDecodeError:
            data = {"output": []}
        # print(data)
        if "output" not in data:
            data["output"] = []
        # print("END\n")
        if hasattr(input, "id"):
            data["id"] = input.id
        return self.output_model.model_validate(data)
