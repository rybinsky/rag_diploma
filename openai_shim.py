# openai_shim.py
import os
import time
from typing import Any, Dict, Optional

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

# Куда проксируем
UPSTREAM_CHAT_BASE = os.environ.get("UPSTREAM_CHAT_BASE", "http://localhost:8765/v1")
UPSTREAM_EMB_BASE = os.environ.get("UPSTREAM_EMB_BASE", "http://localhost:8865/v1")

# Таймауты
TIMEOUT = float(os.environ.get("SHIM_TIMEOUT", "180"))

app = FastAPI()


def _strip_chat_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """
    Делает запрос максимально "ванильным" для vLLM/OpenAI-like chat:
    оставляем только то, что почти всегда поддерживается.
    """
    allowed = {
        "model",
        "messages",
        "temperature",
        "top_p",
        "n",
        "max_tokens",
        "max_completion_tokens",
        "presence_penalty",
        "frequency_penalty",
        "stop",
        "seed",
        "stream",
        # extra_body иногда нужен тебе для vLLM (enable_thinking и т.п.)
        "extra_body",
    }
    clean = {k: v for k, v in payload.items() if k in allowed}

    # Гарантируем минимально нужные
    clean.setdefault("temperature", 0)
    clean.setdefault("top_p", 1)
    clean.setdefault("n", 1)
    clean.setdefault("stream", False)

    # vLLM иногда не любит None в max_tokens-полях
    if clean.get("max_tokens") is None:
        clean.pop("max_tokens", None)
    if clean.get("max_completion_tokens") is None:
        clean.pop("max_completion_tokens", None)

    # Частая проблема: GraphRAG/fnllm может присылать system="" или странные роли.
    # Тут не чистим aggressively — пусть upstream решает.
    return clean


def _strip_embeddings_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    allowed = {"model", "input", "encoding_format", "dimensions", "user"}
    clean = {k: v for k, v in payload.items() if k in allowed}
    return clean


def _normalize_chat_response(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Гарантируем, что GraphRAG/fnllm получит choices[0].message.content.
    Некоторые OpenAI-like сервера могут вернуть choices пустым/или content=None.
    """
    if not isinstance(data, dict):
        return {
            "id": "chatcmpl-shim",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": "unknown",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": ""}, "finish_reason": "stop"}],
        }

    choices = data.get("choices")
    if not choices or not isinstance(choices, list):
        data["choices"] = [{"index": 0, "message": {"role": "assistant", "content": ""}, "finish_reason": "stop"}]
        return data

    # чинит content=None или message отсутствует
    c0 = choices[0] if choices else {}
    msg = c0.get("message") if isinstance(c0, dict) else None
    if not isinstance(msg, dict):
        c0 = dict(c0) if isinstance(c0, dict) else {"index": 0}
        c0["message"] = {"role": "assistant", "content": ""}
        choices[0] = c0
        data["choices"] = choices
        return data

    if msg.get("content") is None:
        msg["content"] = ""
    return data


@app.get("/v1/models")
async def models():
    # Для простоты отдадим объединённый вид (можно и просто chat upstream вернуть)
    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        chat = await client.get(f"{UPSTREAM_CHAT_BASE}/models")
        emb = await client.get(f"{UPSTREAM_EMB_BASE}/models")
    # Возьмём data из обоих, склеим
    try:
        chat_j = chat.json()
        emb_j = emb.json()
        chat_data = chat_j.get("data", []) if isinstance(chat_j, dict) else []
        emb_data = emb_j.get("data", []) if isinstance(emb_j, dict) else []
        return {"object": "list", "data": chat_data + emb_data}
    except Exception:
        # fallback
        return {"object": "list", "data": []}


@app.post("/v1/chat/completions")
async def chat_completions(req: Request):
    payload = await req.json()
    clean = _strip_chat_payload(payload)

    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        r = await client.post(f"{UPSTREAM_CHAT_BASE}/chat/completions", json=clean)

    # Пробрасываем ошибки “как есть”, но в стиле OpenAI
    if r.status_code >= 400:
        return JSONResponse(
            status_code=r.status_code,
            content={"error": {"message": r.text, "type": "upstream_error", "code": r.status_code}},
        )

    data = r.json()
    data = _normalize_chat_response(data)
    return JSONResponse(status_code=200, content=data)


@app.post("/v1/embeddings")
async def embeddings(req: Request):
    payload = await req.json()
    clean = _strip_embeddings_payload(payload)

    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        r = await client.post(f"{UPSTREAM_EMB_BASE}/embeddings", json=clean)

    if r.status_code >= 400:
        return JSONResponse(
            status_code=r.status_code,
            content={"error": {"message": r.text, "type": "upstream_error", "code": r.status_code}},
        )

    return JSONResponse(status_code=200, content=r.json())
