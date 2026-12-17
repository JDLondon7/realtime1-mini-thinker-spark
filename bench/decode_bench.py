#!/usr/bin/env python3
"""Single-stream decode speed and MTP acceptance against an OpenAI-compatible vLLM server.

Tokens are counted from `usage` (with speculative decoding one stream chunk can carry several tokens,
so counting chunks undercounts). Warm-up requests run first (kernels autotune after boot), then each
measured request uses a fixed seed so sampled text repeats run to run and only the server config differs.

  python3 bench/decode_bench.py --temp 0.6           # sampled (top_p 0.9, top_k 30)
  python3 bench/decode_bench.py --temp 0             # greedy
"""
import argparse
import json
import re
import statistics
import time
import urllib.request

PROMPTS = [
    "Explain how a heat pump moves heat from a cold place to a warm one.",
    "Describe the water cycle for a curious ten-year-old.",
    "Walk me through how a bill becomes a law in a parliamentary system.",
    "Explain what a hash table is and why lookups are fast on average.",
    "Give a short history of the printing press and why it mattered.",
]


def metrics(url: str) -> dict:
    txt = urllib.request.urlopen(f"{url}/metrics", timeout=10).read().decode()

    def total(name: str) -> float:
        return sum(float(m) for m in re.findall(r"^vllm:" + name + r"\{[^}]*\} ([0-9.e+]+)$", txt, re.M))

    pos = {int(p): float(v) for p, v in re.findall(
        r"^vllm:spec_decode_num_accepted_tokens_per_pos_total\{[^}]*position=\"(\d+)\"[^}]*\} ([0-9.e+]+)$", txt, re.M)}
    return {"drafts": total("spec_decode_num_drafts_total"), "accepted": total("spec_decode_num_accepted_tokens_total"),
            "pos": pos}


def stream(url: str, model: str, prompt: str, tokens: int, samp: dict) -> tuple[float, float, int]:
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": tokens,
            "ignore_eos": True, "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False}, **samp}
    req = urllib.request.Request(f"{url}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    ttft, n = None, 0
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                continue
            obj = json.loads(line[5:])
            if obj.get("usage"):
                n = obj["usage"]["completion_tokens"]
            ch = obj.get("choices") or []
            if ttft is None and ch and (ch[0].get("delta") or {}).get("content"):
                ttft = time.perf_counter() - t0
    return ttft or 0.0, time.perf_counter() - t0, n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="")
    ap.add_argument("--temp", type=float, default=0.6)
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=4)
    ap.add_argument("--tokens", type=int, default=256)
    a = ap.parse_args()
    model = a.model or json.load(urllib.request.urlopen(f"{a.url}/v1/models"))["data"][0]["id"]
    samp: dict = {"temperature": a.temp}
    if a.temp > 0:
        samp.update(top_p=0.9, top_k=30)

    for i in range(a.warmup):
        stream(a.url, model, PROMPTS[i % len(PROMPTS)], a.tokens, samp)
    m0 = metrics(a.url)
    tps = []
    for i in range(a.runs):
        ttft, tot, n = stream(a.url, model, PROMPTS[i % len(PROMPTS)], a.tokens, {**samp, "seed": 1000 + i})
        tps.append(round((n - 1) / (tot - ttft), 1))
    m1 = metrics(a.url)
    drafts = m1["drafts"] - m0["drafts"]
    out = {"model": model, "temperature": a.temp, "tokens": a.tokens,
           "decode_tok_s_mean": round(statistics.mean(tps), 1), "decode_tok_s_median": statistics.median(tps),
           "runs": tps}
    if drafts:
        out["mtp_tokens_per_step"] = round(1 + (m1["accepted"] - m0["accepted"]) / drafts, 2)
        out["mtp_accept_by_position"] = [round((m1["pos"].get(p, 0) - m0["pos"].get(p, 0)) / drafts, 2)
                                         for p in sorted(m1["pos"])]
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
