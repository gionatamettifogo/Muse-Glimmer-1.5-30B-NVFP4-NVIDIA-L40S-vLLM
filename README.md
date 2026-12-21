# Muse Glimmer 1.5 30B on one NVIDIA L40S

Serve [Meta’s NVFP4 checkpoint](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) with an authenticated OpenAI-compatible API, image input and the [DFlash assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant). Use `meta-models/Muse-Glimmer-1.5-30B` as the model ID.

[Quick start](#quick-start) · [Full context](#full-context-with-four-active-requests) · [Quality](#sparkdash-quality) · [Speed](#speed-on-one-l40s) · [Reproduce](#reproduce-the-benchmarks)

**97.1% sparkDash Quality** across six categories. Muse generated **107 tokens/s** on prose with one stream and **351 tokens/s** in aggregate with four. The full 1,048,576-token window passed a retrieval check with three short requests running alongside it.

![Muse Glimmer scored 97.1% across six sparkDash Quality categories on one NVIDIA L40S](results/quality.png)

## Quick start

Use Linux x86-64 with an NVIDIA L40S, Docker Engine with NVIDIA GPU support, Bash, Python 3.10+, curl, OpenSSL, sha256sum, xargs and ss. Allow disk space for the image, 18 GiB of checkpoints and the runtime caches.

```bash
git clone https://github.com/gionatamettifogo/Muse-Glimmer-1.5-30B-NVFP4-NVIDIA-L40S-vLLM.git
cd Muse-Glimmer-1.5-30B-NVFP4-NVIDIA-L40S-vLLM

# Preserve a key already in use, or generate a new one.
(
  set -eu
  umask 077
  mkdir -p "$HOME/.config/muse-glimmer"
  key="$HOME/.config/muse-glimmer/api-key"
  if [ ! -e "$key" ]; then openssl rand -hex 32 > "$key"; fi
  chmod 600 "$key"
)

./prepare.sh
# Free GPU 0 and port 8001 before starting.
./start.sh
./smoke.sh
```

The default API base is `http://127.0.0.1:8001/v1`. Send the key file contents as a bearer token. Use an SSH tunnel for remote access. Keep the key outside the checkout. Docker mounts the key and both checkpoints read-only. The server reads its key inside the container, keeping it out of Docker command arguments.

```bash
docker logs -f muse-glimmer-1.5-30b-nvfp4-l40s
./test-api.sh
./start.sh restart
./stop.sh
```

Preparation verifies [the model files](weights.sha256) and [the assistant files](draft.sha256) and builds the runtime adapters. It can run while another model is serving. A fresh launch repeats verification. The first launch also compiles GPU kernels. Docker restarts the service after a reboot unless explicitly stopped. The stop script removes only the Muse container and retains cached files.

## Configuration

Copy [.env.example](.env.example) to `.env` for overrides. This is trusted Bash code. Run `chmod 600 .env` and use `./start.sh restart` to apply changes.

| Setting | Default | Meaning |
|---|---|---|
| `HOST`, `PORT` | `127.0.0.1`, `8001` | Loopback HTTP listener |
| `KEY_FILE` | `~/.config/muse-glimmer/api-key` | Absolute path to a single-line key |
| `MEMORY` | `0.95` | Fraction of GPU memory targeted by vLLM |
| `CONTEXT` | `1048576` | Maximum input and output tokens combined per request |
| `MUSE_CACHE` | `~/.cache/muse-glimmer-nvfp4` | Model cache. The adjacent directory ending in `-assistant` holds DFlash |
| `WAIT_TIMEOUT` | `1200` | Seconds to wait for an authenticated model listing |

## Smoke checks

`./smoke.sh` checks HTTP 401 without a key, the authenticated model ID and the answer channel of an arithmetic completion. Pass a local PNG or JPEG as the first argument to read an image and inspect the printed answer. `./test-api.sh` exercises JSON objects, strict schemas, forced, named and automatic tool calls and a two-turn lookup with a structured result, both streamed and non-streamed.

On 21 December 2026, the live API returned the expected 42, read the percentage and item count from a benchmark screenshot, and passed all 12 API checks. A single image was tested.

## Runtime

[config.sh](config.sh) pins the vLLM 0.35.0 image and checkpoint revisions. This recipe adapts the [DGX Spark launcher](https://github.com/gionatamettifogo/Muse-Glimmer-1.5-30B-NVFP4-DGX-Spark-vLLM) for a single L40S. Its model implementation comes from [vLLM PR 75696](https://github.com/vllm-project/vllm/pull/75696). [prepare-vision.py](prepare-vision.py) checks the model source and adapts processor defaults to the installed API. [prepare-chat.py](prepare-chat.py) checks the pinned parser files and template before generating read-only mounts. Forced tool choices, JSON output and explicit no-thinking requests open the answer channel directly. Automatic tool calls and ordinary reasoning keep Muse’s native channels.

On the L40S (SM89), vLLM selected Marlin weight-only FP4 with 16-bit activations (W4A16). This preserves the NVFP4 checkpoint on disk. The Blackwell activation packing adapter is unnecessary on this GPU. Both models used FlashAttention 2 for decoder attention. Muse handles images while the assistant drafts from text. The combined model load took 18.48 GiB of GPU memory.

The warm engine reported 20.67 GiB of committed KV cache and estimated a shared capacity of 1,580,265 tokens. It advertised 1,048,576 tokens per request. This pool can fit one full window alongside shorter requests. Four simultaneous full windows exceed the available cache.

The scheduler allows four active sequences and up to 4,096 tokens per batch. The `--long-prefill-token-threshold 512` setting limits each long prompt to 512 tokens per scheduling step when other requests compete for the GPU. A single prompt can use the full batch. Both KV caches use BF16. DFlash proposes up to 15 tokens per step for the main model to verify. Medium reasoning is the default. The API allows up to 32 images in a request and disables video. Check capacity in startup logs before scheduling multiple long prompts.

## Full context with four active requests

The [mixed workload test](results/context.json) used the entire 1,048,576-token budget on 21 December 2026. One chat request supplied **1,048,448 uncached tokens** and reserved 128 tokens for the answer. Muse returned the three six-digit codes in order in nine output tokens, finishing in **16 min 19 s**. The codes were placed near 10%, 50% and 90% of the prompt. The test checks retrieval from synthetic filler text. Other tasks can have different accuracy and latency.

While vLLM was still processing that input, three more requests arrived together. Each had 171 input tokens and asked for a different sequence of 50 numbers. All three produced the correct 100-token response in 13.06 seconds each, before the long request finished. The vLLM running-request counter reached four. The GPU used 42,859 of 46,068 MiB during this test, about 93% of usable memory.

Run `./test-context.sh` against an idle endpoint to repeat the check. It uses the tokenizer to size the prompt, disables thinking, and starts the three short requests at 50% KV usage. It checks the token budget, the returned codes and numbers and the number of simultaneous requests. The local report goes to `.state/context.json`.

## sparkDash Quality

The default suite completed all 1,238 prompts in 20 min 14 s at concurrency four (suite v2, scoring v4). The **97.1%** score is the unweighted mean of six category percentages. The 95% interval reported by sparkDash was **96.2–97.9%**. Across all prompts, Muse returned **1,189 correct answers (96.0%)**, 48 incorrect answers and one unscored answer. There were no request errors.

| Category | Correct / scored | Score |
|---|---:|---:|
| QA | 147 / 150 | 98.0% |
| Reasoning | 197 / 200 | 98.5% |
| Arithmetic chain | 199 / 200 | 99.5% |
| State tracking | 200 / 200 | 100% |
| GSM8K Platinum | 188 / 188 | 100% |
| MMLU-Pro | 258 / 299 | 86.3% |

MMLU-Pro accounted for 41 of the 48 incorrect answers. One more MMLU-Pro response reached its 6,144-token cap without a final answer. SparkDash excluded it from the category score. The separate [full-context check](#full-context-with-four-active-requests) and the vision smoke test are independent of this text score.

## Speed on one L40S

Measurements from 21 December 2026 use the 1,048,576-token configuration with four slots, vision enabled and DFlash active. The benchmark client reached the authenticated endpoint over SSH. The [aggregate results](results/summary.json) contain the exact settings, counts and timings.

### Decode

| Streams | Prose total | Prose per stream | Counting total | Counting per stream |
|---:|---:|---:|---:|---:|
| 1 | 107.05 | 107.05 | 354.11 | 354.11 |
| 2 | 191.54 | 99.77 | 656.98 | 361.95 |
| 4 | 350.67 | 96.74 | 977.34 | 310.77 |

All rates are generated tokens per second. Prose asks for an explanation of hash maps. The default structured prompt counts from 1 to 200. The predictable sequence shows how much the workload can affect speculative decoding. For general writing, use the prose result as the starting point.

Each level used one simultaneous wave with thinking enabled, temperature 0.7 and a 400-token cap. All 14 streams reached 400 generated tokens without request errors. The total uses the interval from the first stream’s first token to the last stream’s last token. The per-stream column averages rates measured over each stream’s own interval. These short runs include reasoning and can vary with sampling.

![sparkDash prose decode at one, two and four streams on an NVIDIA L40S](results/prose.png)

![sparkDash structured counting decode at one, two and four streams on an NVIDIA L40S](results/decode.png)

### Prefill

At 4K, the first token arrived after 1.39 seconds. At 256K, it took 123.81 seconds. The seven levels used 17 requests with fresh prefixes. The benchmark subtracts cached tokens and corrects time to first token for 121.4 ms of measured overhead. The card shows the median-rate sample at each level. It used three samples per size through 32K, two each at 64K and 128K and one at 256K.

![sparkDash prefill and time to first token from 4K to 256K on an NVIDIA L40S](results/prefill.png)

## Reproduce the benchmarks

Use [sparkDash 2.91.0](https://github.com/MiaAI-Lab/sparkDash/tree/86f972e2fa9885b2bccdfd471e87ee547bf3af00) with an existing monitored unit and key for port 8001. Run the following on the dashboard machine with access to the local API. The Python runner verifies the live model ID before starting each job. It sends no key to the benchmark routes. The dashboard uses its stored credentials. Keep the endpoint free of other requests during measurements.

```bash
export SPARK_ID='your-unit-id'
python3 benchmark.py all
# To follow an existing job after disconnecting, use its printed ID.
python3 benchmark.py quality --follow YOUR_RUN_ID
```

The commands `decode`, `prefill`, `prose` and `quality` also work individually. Use `--port` for a different monitored port and `SPARKDASH_URL` for a different dashboard base URL. Detailed runs stay in sparkDash history. The script saves aggregate data under `.state/`.

### Render the images

Use Bun, npm and the pinned sparkDash checkout. The renderer uses the [sparkDash share cards](https://github.com/MiaAI-Lab/sparkDash/blob/86f972e2fa9885b2bccdfd471e87ee547bf3af00/src/components/SparkPage/benchShareCard.ts) with hardware and runtime labels. It reads only the exported aggregates.

```bash
npm install --prefix .state --no-audit --no-fund @napi-rs/canvas@1.2.0
export SPARKDASH_SRC=../sparkDash
bun render.mjs --saved   # Redraw the included data
bun render.mjs           # Replace the images and summary after all four new runs
```

The repository contains scripts and aggregate results. Downloaded weights and software remain subject to their upstream terms.
