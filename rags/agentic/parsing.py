import json
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple


def stringify_model_output(out: Any) -> str:
    if hasattr(out, "content"):
        return out.content or ""
    return out if isinstance(out, str) else str(out)


def extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None

    # 1) pure JSON
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    # 2) fenced ```json { ... } ```
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass

    # 3) first { ... } blob
    m = re.search(r"(\{.*\})", text, flags=re.DOTALL)
    if m:
        candidate = m.group(1)
        last = candidate.rfind("}")
        if last != -1:
            candidate = candidate[: last + 1]
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass

    return None


def tool_schema(tools: Sequence[Any]) -> str:
    lines = []
    for t in tools:
        name = getattr(t, "name", t.__class__.__name__)
        desc = getattr(t, "description", "") or ""
        args_schema = getattr(t, "args_schema", None)
        args_hint = ""

        if args_schema is not None:
            try:
                fields = getattr(args_schema, "model_fields", None)
                if fields:
                    parts = []
                    for k, v in fields.items():
                        typ = getattr(v.annotation, "__name__", str(v.annotation))
                        parts.append(f"{k}: {typ}")
                    args_hint = ", ".join(parts)
            except Exception:
                args_hint = ""

        lines.append(f"- {name}({args_hint}): {desc}" if args_hint else f"- {name}: {desc}")

    return "\n".join(lines)


def format_history(steps: List[Tuple[Dict[str, Any], str]]) -> str:
    if not steps:
        return "None"
    out: List[str] = []
    for i, (action, obs) in enumerate(steps, 1):
        out.append(f"Step {i} Action: {json.dumps(action, ensure_ascii=False)}")
        out.append(f"Step {i} Observation: {obs}")
    return "\n".join(out)
