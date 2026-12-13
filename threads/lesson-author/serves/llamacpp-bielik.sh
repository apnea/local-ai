#!/usr/bin/env bash
# Bielik serving for the lesson-author screens: llama.cpp CUDA server in docker.
#   up    start the server, wait until healthy on http://127.0.0.1:8082
#   down  remove the container
#
# If the container dies at model load, the image likely lacks sm_61 (Pascal)
# CUDA kernels — check `docker logs lesson-author-bielik`. Fallback: build
# llama.cpp locally with
#   cmake -B build -DCMAKE_CUDA_ARCHITECTURES=61 && cmake --build build --target llama-server
# and serve directly:
#   ./build/bin/llama-server -m models/bielik-11b-v3.2/Bielik-11B-v3.2-Instruct.Q4_K_M.gguf \
#     -c 16384 --port 8082
set -uo pipefail
CMD="${1:?usage: llamacpp-bielik.sh up|down}"
NAME=lesson-author-bielik
case "$CMD" in
  up)
    docker rm -f "$NAME" 2>/dev/null || true
    docker run -d --name "$NAME" --gpus all \
      -v "$HOME/src/local-ai/models:/models:ro,z" -p 8082:8080 \
      ghcr.io/ggml-org/llama.cpp:server-cuda \
      -m /models/bielik-11b-v3.2/Bielik-11B-v3.2-Instruct.Q4_K_M.gguf \
      -ngl 34 -c 17408 --flash-attn on -ctk q8_0 -ctv q8_0 \
      --host 0.0.0.0 --port 8080 || exit 1
    for i in $(seq 1 60); do
      if curl -sf http://127.0.0.1:8082/health >/dev/null 2>&1; then
        echo "bielik server healthy on :8082"
        exit 0
      fi
      if [ "$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null)" != "true" ]; then
        echo "server container died — see logs (likely no sm_61 kernels in the image):" >&2
        docker logs --tail 8 "$NAME" 2>&1 | sed 's/^/  /' >&2
        exit 1
      fi
      sleep 5
    done
    echo "server did not become healthy within 300s" >&2
    exit 1
    ;;
  down)
    docker rm -f "$NAME" 2>/dev/null || true
    ;;
  *)
    echo "usage: llamacpp-bielik.sh up|down" >&2
    exit 1
    ;;
esac
