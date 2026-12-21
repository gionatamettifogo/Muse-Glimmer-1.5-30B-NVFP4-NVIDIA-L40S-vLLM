#!/usr/bin/env bash
# Shared by launch and validation scripts.
# shellcheck disable=SC2034,SC1091
set -euo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"
if [[ -f .env ]]; then source .env; fi

NAME=muse-glimmer-1.5-30b-nvfp4-l40s
MODEL=meta-models/Muse-Glimmer-1.5-30B
REVISION=10be8b0abc62ea899ac715f7d9ad29517b203604
DRAFT_REVISION=29586efd3008f8df8f0c6fd573ec283e3cd85e43
CACHE="${MUSE_CACHE:-$HOME/.cache/muse-glimmer-nvfp4}"
DRAFT_CACHE="$CACHE-assistant"
IMAGE=vllm/vllm-openai@sha256:d1fdd7c61c747b95f00d537e5209733025e207e32b6af81ab3028ccf424cbef0
VLLM_DIR=/usr/local/lib/python3.14/dist-packages/vllm
GRAMMAR=v1/structured_output/backend_xgrammar.py
PROTOCOL=entrypoints/openai/chat_completion/protocol.py
REASONING=reasoning/muse_glimmer_reasoning_parser.py
TOOLS=tool_parsers/muse_glimmer_tool_parser.py

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8001}"
CONTEXT="${CONTEXT:-1048576}"
MEMORY="${MEMORY:-0.95}"
KEY_FILE="${KEY_FILE:-$HOME/.config/muse-glimmer/api-key}"
endpoint() {
  [[ -s "$KEY_FILE" && "$KEY_FILE" = /* ]] || { echo "Missing absolute key path. See README.md." >&2; exit 1; }
  URL="http://$HOST:$PORT"
}
