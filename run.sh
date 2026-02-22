#!/bin/bash

LLM_POD="qwen3vl-30b-vllm-h100-5db4d4f955-llhk6"
EMBED_POD="baai-bge-base-en-v1-5-f9db4967b-l59rw "
LLM_PORT_POD=8000
EMBED_PORT_POD=8000
NAMESPACE="llm-ucp"
LLM_PORT=8765
EMBED_PORT=8865

kubectl port-forward $LLM_POD -n $NAMESPACE $LLM_PORT:$LLM_PORT_POD &
LLM_PID=$!

kubectl port-forward $EMBED_POD -n $NAMESPACE $EMBED_PORT:$EMBED_PORT_POD &
EMBED_PID=$!

wait_for_port() {
  local port=$1
  for i in {1..10}; do
    if curl -s http://localhost:$port/v1/models >/dev/null; then
      echo "OK: port $port is ready"
      return
    fi
    echo "Waiting ${port}..."
    sleep 1
  done
  echo "ERROR: port $port not responding"
  kill $LLM_PID $EMBED_PID 2>/dev/null
  exit 1
}

# wait_for_port $LLM_PORT
wait_for_port $EMBED_PORT

python3 main.py

kill $LLM_PID $EMBED_PID 2>/dev/null
