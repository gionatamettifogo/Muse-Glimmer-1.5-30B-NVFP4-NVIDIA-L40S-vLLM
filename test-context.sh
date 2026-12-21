#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$(readlink -f "$0")")/config.sh"
umask 077
endpoint
export URL MODEL KEY_FILE
exec python3 -u test-context.py
