#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$(readlink -f "$0")")/config.sh"
umask 077
mkdir -p .state/cache
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then docker pull "$IMAGE"; fi
prepare_checkpoint() {
  local repo=$1 revision=$2 snapshot="$3/snapshots/$2" manifest=$4 digest file
  mkdir -p "$snapshot"
  while read -r digest file; do
    [[ "$file" =~ ^[a-zA-Z0-9_.-]+$ && "$digest" =~ ^[a-f0-9]{64}$ ]] || exit 1
    if [[ ! -s "$snapshot/$file" ]]; then
      curl -fLsS --retry 3 "https://huggingface.co/$repo/resolve/$revision/$file" -o "$snapshot/$file.part"
      printf '%s  %s\n' "$digest" "$snapshot/$file.part" | sha256sum -c -
      mv "$snapshot/$file.part" "$snapshot/$file"
    fi
  done < "$manifest"
  (cd "$snapshot" && xargs -P 5 -n 2 bash -ec 'echo "$1  $2" | sha256sum --quiet -c -' --) < "$manifest"
}
prepare_checkpoint "$MODEL-NVFP4" "$REVISION" "$CACHE" weights.sha256
prepare_checkpoint "$MODEL-NVFP4-assistant" "$DRAFT_REVISION" "$DRAFT_CACHE" draft.sha256
if [[ ! -s .state/muse_glimmer.py ]]; then
  curl -fLsS --retry 3 https://raw.githubusercontent.com/vllm-project/vllm/9a768a06047ee64ea7c9b8598d4f3c67e3174162/vllm/model_executor/models/muse_glimmer.py -o .state/muse_glimmer.py.tmp
  mv .state/muse_glimmer.py.tmp .state/muse_glimmer.py
fi
python3 prepare-vision.py
extract_module() {
  docker run --rm --network none --entrypoint cat "$IMAGE" "$VLLM_DIR/$1" > ".state/$2.orig"
}
extract_module "$PROTOCOL" protocol
extract_module "$REASONING" reasoning
extract_module "$TOOLS" tools
extract_module "$GRAMMAR" grammar
python3 prepare-chat.py "$CACHE/snapshots/$REVISION/chat_template.jinja"
echo "Verified both checkpoints and prepared vLLM adapters"
