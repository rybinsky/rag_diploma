import asyncio
import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .parsing import extract_json_object, format_history, stringify_model_output, tool_schema


@dataclass
class CustomAgentExecutor:
    model: Any
    tools: Sequence[Any]
    system_prompt: str
    max_iterations: int = 8
    llm_semaphore: Optional[asyncio.Semaphore] = None
    tool_semaphore: Optional[asyncio.Semaphore] = None
    verbose: bool = False

    def _dbg(self, msg: str) -> None:
        if self.verbose:
            print(msg)

    async def ainvoke(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        self._dbg("[AGENT] start ainvoke")

        user_input = inputs.get("input", "")
        steps: List[Tuple[Dict[str, Any], str]] = []

        tool_map: Dict[str, Any] = {getattr(t, "name", t.__class__.__name__): t for t in self.tools}
        tools_text = tool_schema(self.tools)

        instruction = f"""
You are an agent. You can call tools.

Available tools:
{tools_text}

You MUST respond with exactly one JSON object, in one of the two forms:

1) Tool call:
{{
  "type": "tool",
  "name": "<tool_name>",
  "args": {{ ... tool arguments ... }}
}}

2) Final answer:
{{
  "type": "final",
  "output": "<final answer text>"
}}

Rules:
- If you need info, call tools.
- Do NOT invent facts.
- If retriever_tool returns NO_DOCUMENTS_FOUND, you can still respond with a final answer explaining insufficient info.
- JSON only. No extra text.
""".strip()

        for step_i in range(self.max_iterations):
            self._dbg(f"[AGENT] iteration {step_i + 1}")

            history_text = format_history(steps)

            prompt = f"""
{self.system_prompt}

{instruction}

User question:
{user_input}

Previous steps:
{history_text}

Now respond with JSON:
""".strip()

            if self.llm_semaphore is None:
                raw = stringify_model_output(await self.model.ainvoke(prompt))
            else:
                self._dbg("[AGENT] waiting LLM semaphore")
                async with self.llm_semaphore:
                    raw = stringify_model_output(await self.model.ainvoke(prompt))

            self._dbg(f"[AGENT] model response len={len(raw)}")

            data = extract_json_object(raw)
            if not isinstance(data, dict) or "type" not in data:
                self._dbg("[AGENT] invalid json, returning raw as output")
                return {"output": raw, "intermediate_steps": steps}

            if data["type"] == "final":
                self._dbg("[AGENT] final answer")
                return {"output": str(data.get("output", "")), "intermediate_steps": steps}

            if data["type"] == "tool":
                tool_name = str(data.get("name", ""))
                self._dbg(f"[AGENT] tool call: {tool_name}")

                args = data.get("args") or {}
                if not isinstance(args, dict):
                    args = {}

                tool_obj = tool_map.get(tool_name)
                if tool_obj is None:
                    self._dbg(f"[AGENT] unknown tool: {tool_name}")
                    steps.append((data, json.dumps({"error": "UNKNOWN_TOOL", "tool": tool_name})))
                    continue

                try:
                    if self.tool_semaphore is None:
                        obs = await tool_obj.ainvoke(args)
                    else:
                        self._dbg("[AGENT] waiting TOOL semaphore")
                        async with self.tool_semaphore:
                            obs = await tool_obj.ainvoke(args)
                except TypeError:
                    if self.tool_semaphore is None:
                        obs = await tool_obj.ainvoke(**args)
                    else:
                        self._dbg("[AGENT] waiting TOOL semaphore")
                        async with self.tool_semaphore:
                            obs = await tool_obj.ainvoke(**args)
                except Exception as e:
                    obs = json.dumps({"error": "TOOL_EXCEPTION", "message": str(e)}, ensure_ascii=False)

                if not isinstance(obs, str):
                    obs = stringify_model_output(obs)

                steps.append(({"tool": tool_name, "args": args}, obs))
                self._dbg(f"[AGENT] tool {tool_name} done")
                continue

            self._dbg("[AGENT] unknown type, returning raw")
            return {"output": raw, "intermediate_steps": steps}

        self._dbg("[AGENT] max_iterations reached")
        return {"output": "Reached max_iterations without final answer.", "intermediate_steps": steps}


def create_agent_custom(
    model: Any,
    tools: Sequence[Any],
    system_prompt: str,
    max_iterations: int = 8,
    llm_semaphore: Optional[asyncio.Semaphore] = None,
    tool_semaphore: Optional[asyncio.Semaphore] = None,
    verbose: bool = False,
) -> CustomAgentExecutor:
    return CustomAgentExecutor(
        model=model,
        tools=tools,
        system_prompt=system_prompt,
        max_iterations=max_iterations,
        llm_semaphore=llm_semaphore,
        tool_semaphore=tool_semaphore,
        verbose=verbose,
    )
