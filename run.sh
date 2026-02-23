#!/bin/bash
set -euo pipefail

LLM_POD="qwen3vl-30b-vllm-h100-5cdbc74d9f-k27xp"
EMBED_POD="baai-bge-base-en-v1-5-f9db4967b-l59rw"
LLM_PORT_POD=8000
EMBED_PORT_POD=8000
NAMESPACE="llm-ucp"
LLM_PORT=8765
EMBED_PORT=8865
SHIM_PORT=8800

cleanup() {
  kill ${SHIM_PID:-} ${LLM_PID:-} ${EMBED_PID:-} 2>/dev/null || true
  wait ${SHIM_PID:-} ${LLM_PID:-} ${EMBED_PID:-} 2>/dev/null || true
}
trap cleanup EXIT INT TERM

ensure_port_free() {
  local port=$1
  if lsof -nP -iTCP:$port -sTCP:LISTEN >/dev/null 2>&1; then
    echo "ERROR: port $port already in use:"
    lsof -nP -iTCP:$port -sTCP:LISTEN || true
    exit 1
  fi
}

wait_for_port() {
  local port=$1
  for i in {1..30}; do
    if curl -s "http://127.0.0.1:$port/v1/models" >/dev/null; then
      echo "OK: port $port is ready"
      return 0
    fi
    echo "Waiting ${port}..."
    sleep 1
  done
  echo "ERROR: port $port not responding"
  exit 1
}

ensure_port_free $LLM_PORT
ensure_port_free $EMBED_PORT
ensure_port_free $SHIM_PORT

kubectl port-forward "$LLM_POD" -n "$NAMESPACE" "$LLM_PORT:$LLM_PORT_POD" >/tmp/llm_pf.log 2>&1 &
LLM_PID=$!

kubectl port-forward "$EMBED_POD" -n "$NAMESPACE" "$EMBED_PORT:$EMBED_PORT_POD" >/tmp/emb_pf.log 2>&1 &
EMBED_PID=$!

wait_for_port $LLM_PORT
wait_for_port $EMBED_PORT

echo "LLM models:"
curl -sS "http://127.0.0.1:$LLM_PORT/v1/models" | head -c 500 && echo
echo "EMBED models:"
curl -sS "http://127.0.0.1:$EMBED_PORT/v1/models" | head -c 500 && echo

export UPSTREAM_CHAT_BASE="http://127.0.0.1:$LLM_PORT/v1"
export UPSTREAM_EMB_BASE="http://127.0.0.1:$EMBED_PORT/v1"
export SHIM_TIMEOUT="180"

uvicorn openai_shim:app --host 127.0.0.1 --port $SHIM_PORT --log-level warning >/tmp/shim.log 2>&1 &
SHIM_PID=$!

wait_for_port $SHIM_PORT

echo "SHIM models:"
curl -sS "http://127.0.0.1:$SHIM_PORT/v1/models" | head -c 500 && echo

python3 main.py