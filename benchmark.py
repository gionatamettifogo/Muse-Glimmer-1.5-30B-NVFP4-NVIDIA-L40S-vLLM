#!/usr/bin/env python3
"""Run sparkDash jobs on an existing monitored endpoint, retaining aggregates only."""
import argparse
import json
import os
import time
import urllib.parse
import urllib.request
from pathlib import Path

MODEL = "meta-models/Muse-Glimmer-1.5-30B"
DECODE = dict(concurrencies=[1, 2, 4, 8, 16], maxTokens=400, temperature=0.7, thinking=True)
JOBS = {
    "decode": ("bench", dict(DECODE, promptType="structured")),
    "prefill": ("prefill-bench", dict(contextSizes=[4096, 8192, 16384, 32768, 65536, 131072, 262144])),
    "prose": ("bench", dict(DECODE, promptType="prose")),
    "quality": ("quality-bench", dict(categories=["qa", "reason", "arith", "track", "gsm8k", "mmlupro"],
                                     concurrency=16, label="L40S NVFP4 + DFlash")),
}
STATE = Path(__file__).resolve().parent / ".state"
CLIENT = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def api(path, body=None):
    base = os.environ.get("SPARKDASH_URL", "http://127.0.0.1:5555").rstrip("/")
    unit = urllib.parse.quote(os.environ["SPARK_ID"], safe="")
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(f"{base}/api/sparks/{unit}/{path}", data,
                                 {"Content-Type": "application/json"})
    with CLIENT.open(req, timeout=45) as response:
        return json.load(response)


def pick(value, fields):
    return {k: value[k] for k in fields.split()}


def aggregate(kind, job):
    if job["status"] != "completed" or job["config"]["modelId"] != MODEL:
        raise ValueError("Expected a completed Muse benchmark")
    out = pick(job, "status startedAt completedAt durationMs")
    config = job["config"]
    if any(config.get(k) != v for k, v in JOBS[kind][1].items() if k != "label"):
        raise ValueError("The saved job does not match the requested benchmark settings")
    rows = job["results"]
    if kind == "quality":
        out["config"] = pick(config, "modelId suiteVersion scoringVersion categories concurrency")
        out["results"] = pick(rows, "overallPct overallCi")
        out["results"]["categories"] = {
            name: pick(row, "passed total scored pct errors truncated disputed ci")
            for name, row in rows["categories"].items()
        }
        if (set(rows["categories"]) != set(config["categories"])
                or len(rows["items"]) != sum(r["total"] for r in rows["categories"].values())):
            raise ValueError("Incomplete quality results")
    else:
        fields = ("concurrency streamsOk streamsFailed meanDecodeTps medianDecodeTps "
                  "aggregateDecodeTps meanTtftMs totalCompletionTokens totalDecodeTokens"
                  if kind in ("decode", "prose") else
                  "targetTokens promptTokens prefillTps method cachedTokens samples "
                  "samplesRequested lowConfidence overheadMs ttftMs")
        level, expected = (("targetTokens", "contextSizes") if kind == "prefill"
                           else ("concurrency", "concurrencies"))
        if [r[level] for r in rows] != config[expected]:
            raise ValueError("Missing benchmark levels")
        if not rows or any(r["error"] or r["model"] != MODEL for r in rows):
            raise ValueError("Failed requests or unexpected model. Inspect sparkDash history.")
        out["config"] = pick(config, "modelId " + " ".join(JOBS[kind][1]))
        out["results"] = [pick(r, fields) for r in rows]
    return out


def run(kind, port, follow):
    route, options = JOBS[kind]
    path = f"llm/{route}"
    if not follow:
        probes = api("metrics")["metrics"]["llm"]
        if not any(p["port"] == port and p["available"] and p["modelId"] == MODEL for p in probes):
            raise SystemExit("Wait for the Muse probe on the selected port")
        job = api(path, {"port": port, "modelId": MODEL, **options})
        follow = job["benchId"]
        print(kind, "run ID", follow, flush=True)
    path += "/" + urllib.parse.quote(follow, safe="")
    previous = None
    while True:
        job = api(path)
        status = job["status"]
        progress = job.get("progress", {})
        msg = (status, progress.get("done", progress.get("completedLevels", 0)),
               "/", progress.get("total", progress.get("totalLevels", "?")))
        if msg != previous:
            print(time.strftime("%H:%M:%S"), kind, *msg, flush=True)
            previous = msg
        if status != "running":
            break
        time.sleep(15 if kind == "quality" else 5)
    result = aggregate(kind, job)
    out = STATE / (kind + ".json")
    out.with_suffix(".tmp").write_text(json.dumps(result, indent=2) + "\n")
    out.with_suffix(".tmp").replace(out)
    print("Saved", out.name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=[*JOBS, "all"])
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--follow", help="Follow an existing sparkDash job without starting a new one")
    args = parser.parse_args()
    if not os.environ.get("SPARK_ID") or (args.follow and args.kind == "all"):
        parser.error("Set SPARK_ID and specify one benchmark when using --follow")
    STATE.mkdir(mode=0o700, exist_ok=True)
    for name in JOBS if args.kind == "all" else [args.kind]:
        run(name, args.port, args.follow)
