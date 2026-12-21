#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$(readlink -f "$0")")/config.sh"
if docker container inspect "$NAME" >/dev/null 2>&1; then
  docker stop --timeout 210 "$NAME" >/dev/null
  docker rm "$NAME" >/dev/null
fi
echo "Muse stopped"
