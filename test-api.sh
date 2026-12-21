#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$(readlink -f "$0")")/config.sh"
endpoint
export KEY_FILE MODEL URL
exec python3 -u test-api.py "$@"
