#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$(readlink -f "$0")")/config.sh"
endpoint
export KEY_FILE MODEL URL
export IMAGE_PATH="${1:-}"
python3 - <<'PY'
import json
import base64
import mimetypes
import os
import urllib.error
import urllib.request
from pathlib import Path

url = os.environ["URL"]
model = os.environ["MODEL"]
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
try:
    opener.open(url + "/v1/models", timeout=10)
except urllib.error.HTTPError as exc:
    if exc.code != 401:
        raise
    print("Unauthenticated request rejected (401)")
else:
    raise SystemExit("Missing authentication on /v1/models")

key = Path(os.environ["KEY_FILE"]).read_text().strip()
def request(path, data=None):
    req = urllib.request.Request(url + path, data, {
        "Authorization": "Bearer " + key, "Content-Type": "application/json"
    })
    with opener.open(req, timeout=360) as response:
        return json.load(response)

info = request("/v1/models")["data"][0]
if info["id"] != model:
    raise SystemExit("Unexpected model on shared port")
print("Authenticated model", model, "context", info.get("max_model_len"))
body = {"model": model, "temperature": 0, "max_tokens": 2048, "reasoning_effort": "low",
        "messages": [{"role": "user", "content": "What is 17 + 25? Respond with the number only."}]}
result = request("/v1/chat/completions", json.dumps(body).encode())
if (result["choices"][0]["message"]["content"] or "").strip() != "42":
    raise SystemExit("Expected a single 42 in the answer channel")
print("Chat completion passed", result["usage"]["completion_tokens"], "generated tokens")
if os.environ["IMAGE_PATH"]:
    path = Path(os.environ["IMAGE_PATH"])
    mime = mimetypes.guess_type(path.name)[0]
    if mime not in ("image/jpeg", "image/png"):
        raise SystemExit("Provide a PNG or JPEG")
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    body["messages"][0]["content"] = [
        {"type": "image_url", "image_url": {"url": "data:" + mime + ";base64," + encoded}},
        {"type": "text", "text": "In one sentence, describe the image and quote its largest number, if any."},
    ]
    answer = request("/v1/chat/completions", json.dumps(body).encode())["choices"][0]["message"]["content"]
    if not answer:
        raise SystemExit("No image answer returned")
    print("Image answer:", answer)
PY
