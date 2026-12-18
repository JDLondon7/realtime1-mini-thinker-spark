# Realtime1-mini-Thinker on one DGX Spark: 2× faster decode

**Built with Fish Audio.**

A serving recipe for [Fish Audio Realtime1-mini-Thinker](https://huggingface.co/fishaudio/realtime1-mini-thinker)
(35B-A3B speech-in / text-out, Qwen3.5-MoE backbone) on a single NVIDIA DGX Spark (GB10, 128 GB unified memory),
using vLLM + vLLM-Omni. It uses the NVFP4 checkpoint
[JDlondon/Realtime1-mini-Thinker-NVFP4-W4A16](https://huggingface.co/JDlondon/Realtime1-mini-Thinker-NVFP4-W4A16).

Single-stream decode on the GB10 is memory-bandwidth bound (~273 GB/s), so the recipe cuts the bytes read per
token and turns MTP speculative decoding up to K=2. It takes the model from 57 to 123 tok/s with identical
results on an exact-number quality gate, and uses 21 GiB less memory.

## Results

Same NVFP4 checkpoint, same GB10, thinking off. Rows marked "decode" use `bench/decode_bench.py`
(256 tokens, 4 warm-up + 10 seeded runs, tokens counted from `usage`).

- **Original**: the straightforward config on an earlier vLLM-Omni build (where we started).
- **Baseline**: the same straightforward config (`config/baseline.yaml`) on this repo's image. The newer
  vLLM + vLLM-Omni alone is worth about 30%.
- **Tuned**: this recipe (`config/thinker_spark.yaml`) on this repo's image.

| Metric | Original | Baseline | Tuned |
|---|---|---|---|
| Decode, temperature 0.6 / top-p 0.9 / top-k 30 | 56.8 tok/s | 74.6 tok/s | **123.2 tok/s** |
| Decode, greedy | 58.1 tok/s | 78.1 tok/s | **123.8 tok/s** |
| MTP tokens per step (0.6) | 1.74 (K=1) | 1.90 (K=1) | 2.25 (K=2) |
| bench4: 500-token answer | 56.5–57.1 tok/s | 73.5–75.1 tok/s | 108.9–118.3 tok/s |
| bench4: 3 concurrent requests | 136.4 tok/s | 156.4 tok/s | 217.1 tok/s |
| bench4: time to first token | 126–141 ms | 105–113 ms | 89–101 ms |
| GPU memory | 52.7 GiB | ~53 GiB | 31.4 GiB |
| Quality gate, greedy | 18/18 | 18/18 | 18/18 |
| Quality gate, 0.6 (3 passes) | 54/54 | 54/54 | 54/54 |

The quality gate is a private 10-case suite (8 self-repair cases plus 2 negatives) that checks exact decimal
values and their polarity in the spoken answer. All three pass it in full. No public audio benchmarks
(MMAU, MMSU, MMAR) were re-run on the quantized model; see [Fish's model card](https://huggingface.co/fishaudio/realtime1-mini-thinker)
for the BF16 numbers.

## Quick start

Requires: a DGX Spark (or another Blackwell GPU with ~40 GB free), Docker with the NVIDIA runtime, and
`hf` (`pip install -U huggingface_hub`).

```bash
git clone https://github.com/JDLondon7/realtime1-mini-thinker-spark && cd realtime1-mini-thinker-spark
./download.sh        # ~26 GB into ~/models/Realtime1-mini-Thinker-NVFP4-W4A16
./serve.sh           # builds the image on first run, then serves on 127.0.0.1:8000
```

The first `serve.sh` builds the image (it pulls the ~28 GB vLLM base) and the first boot JIT-compiles kernels,
so allow 15+ minutes. Later boots take 3–5 minutes. Measure after a couple of minutes of warm traffic: the first
minutes after a boot decode noticeably slower.

Text request:

```bash
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "realtime1-mini-thinker",
  "messages": [{"role": "user", "content": "Explain a heat pump in two sentences."}]
}'
```

Audio request (16 kHz mono WAV, base64):

```bash
B64=$(base64 -w0 question.wav)
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "realtime1-mini-thinker",
  "messages": [{"role": "user", "content": [
    {"type": "input_audio", "input_audio": {"data": "'"$B64"'", "format": "wav"}}
  ]}]
}'
```

Stop with `./stop.sh`. Compare against the baseline with `LM_HEAD_QUANT= CONFIG=config/baseline.yaml ./serve.sh`.

## What the recipe changes, and why

Each row was one change per boot, measured with seeded decode runs at temperature 0.6, and kept only if it
won and passed the gate at both temperatures. Measured on an earlier vLLM-Omni build, so the absolute numbers
are lower than the table above; the step sizes are what matter.

| Step | tok/s | Kept? | Why |
|---|---|---|---|
| Straightforward config (BF16 dense layers, MTP K=1) | 53.1 | baseline | |
| + FP8 KV, fixed 5 GiB KV pool, Marlin atomic add, MTP K=2 probabilistic | 49.1 | partly | K=2 alone was slower: the MTP drafter reads the 1 GB BF16 `lm_head` once per draft token |
| + NVFP4 drafter `lm_head` | 65.7 | yes | makes the extra draft token cheap |
| K=1 / K=3 at this point | 58.7 / 58.1 | no | K=2 is the sweet spot |
| + load-time NVFP4 weight-only for GDN and attention projections | ~87 | yes | the checkpoint only quantizes routed experts; these dense layers run on every token |
| + NVFP4 target `lm_head`, shared by the drafter | 98–101 | yes | the biggest single matrix left; needs the small image patch below |
| + BF16 GDN recurrent state (checkpoint asks for FP32) | 105.6–107.5 | **yes (final)** | halves state traffic per step |
| + FP8 shared experts | 108.7 | no | within noise, extra risk |
| K=3 on the final config | 94.4 | no | acceptance of the third token too low |

What is quantized where:

| Weights | In the checkpoint | At load time (this recipe) |
|---|---|---|
| Routed experts (40 × 256) | NVFP4 W4A16 | — |
| GDN `in_proj_qkvz` / `out_proj`, attention `qkv_proj` / `o_proj` | BF16 | NVFP4 W4A16 (Marlin) |
| `lm_head` (target and MTP drafter) | BF16 | NVFP4 |
| Shared experts, router, embeddings, MTP layer, audio encoder | BF16 | BF16 |
| KV cache / GDN state | — | FP8 / BF16 |

## Configuration knobs

All `serve.sh` settings are environment variables.

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_DIR` | `~/models/Realtime1-mini-Thinker-NVFP4-W4A16` | checkpoint directory |
| `CONFIG` | `config/thinker_spark.yaml` | vLLM-Omni deploy config |
| `HOST` / `PORT` | `127.0.0.1` / `8000` | bind address; set `API_KEY` before exposing it |
| `API_KEY` | empty | passed to `--api-key` |
| `THINKING` | `1` | `0` skips the `<think>` block by default (lowest voice latency) |
| `LM_HEAD_QUANT` | `nvfp4` | `nvfp4`, `fp8`, or empty for a BF16 `lm_head` |
| `SERVED_NAME` / `CONTAINER` / `IMAGE` | see script | names |
| `BOOT_TIMEOUT` | `900` | seconds to wait for the API |
| `EXTRA_ARGS` / `EXTRA_DOCKER_ARGS` | empty | appended to `vllm serve` / `docker run` |
| `DRY_RUN` | `0` | `1` prints the docker commands and starts nothing |

The config serves up to 4 concurrent requests with a 32K context and uses about 31 GiB. Sampling defaults
are temperature 0.6 / top-p 0.9 / top-k 30, the model card's setting for live calls.

## What's in the repo

| Path | What |
|---|---|
| `serve.sh`, `stop.sh`, `download.sh` | launch, stop, fetch the checkpoint |
| `config/thinker_spark.yaml` | the tuned config |
| `config/baseline.yaml` | the untuned config, for comparison |
| `docker/Dockerfile` | `vllm/vllm-openai` nightly `f8d35134` + vLLM-Omni `8f5d0191` (the commit that added Realtime1-Mini support); the build fails if any vLLM base package changes |
| `docker/patch_vllm_omni_compat.py` | small compatibility shim between that vLLM-Omni commit and that vLLM nightly |
| `docker/patch_target_lm_head.py` | adds `VLLM_TARGET_LM_HEAD_QUANT`: quantizes the target `lm_head` at load, so the MTP drafter shares it |
| `bench/decode_bench.py` | seeded decode benchmark; also reports MTP acceptance per draft position |
| `bench/bench4.sh` | quick TTFT / throughput / concurrency / long-answer check |
| `quantize/quantize_nvfp4_w4a16.py` | the data-free script that made the checkpoint from Fish's BF16 weights |

## License

- The scripts and configs in this repository are MIT licensed (see `LICENSE`).
- The model is **not** MIT. Realtime1-mini-Thinker and the NVFP4 checkpoint are Fish Audio Materials under the
  [Fish Audio Community License 1.1](https://huggingface.co/fishaudio/realtime1-mini-thinker/blob/main/LICENSE).
  Read it before you use the model. In short: redistributions must ship the license and a notice, products must
  show "Built with Fish Audio", commercial use is subject to a revenue threshold, and offering the model as a
  hosted service needs a separate license from Fish Audio.
- This is a community project. It is not affiliated with, sponsored by or endorsed by Fish Audio.

## Credits

- [Fish Audio](https://fish.audio) for Realtime1-mini-Thinker.
- [vLLM](https://github.com/vllm-project/vllm) and [vLLM-Omni](https://github.com/vllm-project/vllm-omni), including
  online quantization with per-layer targets and `draft_lm_head_quantization`, which made this recipe a config file
  rather than a re-quantization.
- The DGX Spark community for GB10 tuning notes.
