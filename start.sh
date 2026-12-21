#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$(readlink -f "$0")")/config.sh"
umask 077
endpoint
case "${1:-}" in
  restart) ./stop.sh ;;
  '') ;;
  *) echo 'Usage: ./start.sh [restart]' >&2; exit 2 ;;
esac
running() {
  [[ "$(docker container inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null)" == true ]]
}
if ! running; then
  if [[ -n "$(ss -H -ltn "sport = :$PORT")" ]]; then
    echo "Port $PORT in use. Stop the existing service first." >&2
    exit 1
  fi
  ./prepare.sh
  ./stop.sh >/dev/null
  docker run -d --name "$NAME" --network host --ipc host --gpus device=0 --restart=no \
    -v "$CACHE:/weights:ro" -v "$DRAFT_CACHE:/draft:ro" -v "$KEY_FILE:/run/secrets/api-key:ro" \
    -v "$PWD/.state/muse_glimmer_vision.py:$VLLM_DIR/model_executor/models/muse_glimmer.py:ro" \
    -v "$PWD/.state/protocol.py:$VLLM_DIR/$PROTOCOL:ro" \
    -v "$PWD/.state/reasoning.py:$VLLM_DIR/$REASONING:ro" \
    -v "$PWD/.state/grammar.py:$VLLM_DIR/$GRAMMAR:ro" \
    -v "$PWD/.state/tools.py:$VLLM_DIR/$TOOLS:ro" \
    -v "$PWD/.state/chat_template.jinja:/muse.jinja:ro" \
    -v "$PWD/.state/cache:/root/.cache" -e HF_HUB_OFFLINE=1 \
    --entrypoint bash "$IMAGE" -ec '
      VLLM_API_KEY=$(cat /run/secrets/api-key)
      test -n "$VLLM_API_KEY"
      export VLLM_API_KEY
      exec vllm serve "$@"
    ' -- "/weights/snapshots/$REVISION" --served-model-name "$MODEL" \
    --host "$HOST" --port "$PORT" --max-model-len "$CONTEXT" \
    --gpu-memory-utilization "$MEMORY" --max-num-seqs 4 --max-num-batched-tokens 4096 --long-prefill-token-threshold 512 \
    --kv-cache-dtype bfloat16 --enable-prompt-tokens-details --shutdown-timeout 180 \
    --limit-mm-per-prompt '{"image":32,"video":0}' --mm-encoder-attn-backend TORCH_SDPA \
    --structured-outputs-config '{"backend":"xgrammar"}' \
    --chat-template /muse.jinja --exclude-tools-when-tool-choice-none \
    --default-chat-template-kwargs '{"reasoning_effort":"medium"}' \
    --reasoning-parser muse_glimmer --enable-auto-tool-choice --tool-call-parser muse_glimmer \
    --speculative-config '{"method":"dflash","model":"/draft/snapshots/'"$DRAFT_REVISION"'","num_speculative_tokens":15,"kv_cache_dtype":"bfloat16"}'
fi
echo "Waiting for $MODEL on port $PORT (docker logs -f $NAME)"
deadline=$((SECONDS + ${WAIT_TIMEOUT:-1200}))
while (( SECONDS < deadline )); do
  running || break
  if curl -fs --max-time 5 --noproxy '*' -H @- "$URL/v1/models" \
    <<< "Authorization: Bearer $(cat "$KEY_FILE")" |
    python3 -c 'import json,sys; sys.exit(not any(r["id"] == sys.argv[1] for r in json.load(sys.stdin)["data"]))' "$MODEL" 2>/dev/null; then
    docker update --restart unless-stopped "$NAME" >/dev/null
    echo "Ready on port $PORT"
    exit 0
  fi
  sleep 4
done
echo "Readiness failed. Inspect docker logs $NAME" >&2
exit 1
