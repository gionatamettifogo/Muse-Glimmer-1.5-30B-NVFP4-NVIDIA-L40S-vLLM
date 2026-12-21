"""Exercise one near-limit retrieval prompt and three simultaneous short requests."""
import concurrent.futures
import json
import os
import random
import re
import time
import urllib.request
from pathlib import Path

MODEL = os.environ["MODEL"]
KEY = Path(os.environ["KEY_FILE"]).read_text().strip()
LIMIT = 1048576
SHORT = 3
BUDGET = 128
CODES = ["583194", "247831", "904276"]


def request(path, payload=None):
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(os.environ["URL"] + path,
                                 json.dumps(payload).encode() if payload is not None else None,
                                 {"Authorization": "Bearer " + KEY, "Content-Type": "application/json"})
    with client.open(req, timeout=7200 if payload else 15) as response:
        return response.read().decode() if path == "/metrics" else json.load(response)


def metrics():
    result = {}
    for line in request("/metrics").splitlines():
        for name in ("num_requests_running", "num_requests_waiting", "kv_cache_usage_perc"):
            if line.startswith("vllm:" + name + "{") and MODEL in line:
                result[name] = float(line.split()[-1])
    return result


def body(text):
    return dict(model=MODEL, messages=[dict(role="user", content=text)],
                chat_template_kwargs={"enable_thinking": False})


def long_prompt():
    # Use a fresh prefix to avoid reusing a previous long run.
    rng = random.Random(1234)
    words = ("apple red green blue dog cat silver gold yellow white black stone cloud water "
             "house sky field tree lake rain sun horse wind river air light garden sea moon "
             "sand star road fish bird grass flower").split()

    def filler(n):
        return " ".join(rng.choices(words, k=n))

    text = "\n".join([
        f"Archive {time.time_ns()}. Remember the three station codes. Ignore the filler words.",
        filler(104800), "Station Rowan has code 583194.",
        filler(419200), "Station Aspen has code 247831.",
        filler(419200), "Station Linden has code 904276.",
        filler(104800),
    ])
    end = "\nReturn only the three six-digit codes in order Rowan, Aspen, Linden. Separate with spaces."
    # The chat adapter adds an answer prefix when thinking is disabled.
    # Measure the difference against /tokenize on a small request first.
    probe = "Reply only with OK."
    usage, _ = chat(probe, 8)
    offset = usage["input"] - request("/tokenize", body(probe))["count"]
    count = request("/tokenize", body(text + end))["count"] + offset
    padding = LIMIT - BUDGET - count
    if not 0 <= padding <= 4096:
        raise ValueError(f"Unexpected initial prompt length {count}")
    return text + " apple" * padding + end


def chat(prompt, cap):
    start = time.monotonic()
    reply = request("/v1/chat/completions", dict(body(prompt), temperature=0, max_tokens=cap))
    usage, choice = reply["usage"], reply["choices"][0]
    report = dict(seconds=round(time.monotonic() - start, 2), input=usage["prompt_tokens"],
                  output=usage["completion_tokens"], finish=choice["finish_reason"],
                  cached=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"))
    return report, choice["message"]["content"] or ""


def short_job(offset):
    first = 100 * (offset + 1)
    report, answer = chat(f"Count from {first} to {first+49}. Return only the numbers separated by spaces.", 192)
    report["correct"] = re.findall(r"\d+", answer) == [str(i) for i in range(first, first+50)]
    return report


def main():
    info = request("/v1/models")["data"][0]
    if info["id"] != MODEL or info["max_model_len"] != LIMIT:
        raise SystemExit("Expected Muse with the full context window")
    prompt = long_prompt()
    state = metrics()
    if state["num_requests_running"] or state["num_requests_waiting"]:
        raise SystemExit("Use an idle endpoint")
    print("Starting long prefill with room for", BUDGET, "output tokens")
    peak = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        long = pool.submit(chat, prompt, BUDGET)
        while not long.done():
            state = metrics()
            if state["num_requests_running"] == 1 and state["kv_cache_usage_perc"] >= 0.50:
                break
            time.sleep(2)
        if long.done():
            long.result()
            raise SystemExit("Long request finished before overlap could be tested")
        print("Launching three short prompts during prefill", state)
        short = [pool.submit(short_job, i) for i in range(SHORT)]
        while not all(job.done() for job in short):
            peak = max(peak, metrics()["num_requests_running"])
            time.sleep(0.15)
        results = [job.result() for job in short]
        print("Short results", results, "peak active", peak)
        report, answer = long.result()
    report["codes"] = re.findall(r"\b\d{6}\b", answer)
    report["correct"] = report["codes"] == CODES
    summary = dict(context=LIMIT, max_output=BUDGET, peak_running=peak, long=report, short=results)
    print(json.dumps(summary))
    Path(".state/context.json").write_text(json.dumps(summary, indent=2) + "\n")
    return (report["input"] + BUDGET == LIMIT and report["correct"] and peak >= 4
            and all(r["correct"] for r in results))


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
