#!/bin/bash

# Переменные
LLM_POD="qwen3-8b-7494dbcc87-g4mw2"
EMBED_POD="baai-bge-base-en-v1-5-64958ff5b8-vkzcq"
NAMESPACE="llm-ucp"
LLM_PORT=8765
EMBED_PORT=8865

# Запускаем port-forward и сохраняем PID
kubectl port-forward $LLM_POD -n $NAMESPACE $LLM_PORT:8000 &
LLM_PID=$!

kubectl port-forward $EMBED_POD -n $NAMESPACE $EMBED_PORT:80 &
EMBED_PID=$!

# Ждем и запускаем Python
sleep 2 && python3 main.py

# Убиваем только наши процессы по PID
kill $LLM_PID $EMBED_PID 2>/dev/null