#!/usr/bin/env python3
"""Quantize Fish Realtime1-Mini-Thinker BF16 -> compressed-tensors NVFP4 W4A16.

Quantizes the 32.2B routed MoE experts (mlp.experts.{gate_up_proj,down_proj})
to NVFP4 (E2M1 + FP8 E4M3 group-16 scales + FP32 global scale divisor) using
vLLM's native CUDA scaled_fp4_quant kernel, with shared gate/up global scale
per expert (zero scale-mismatch loss). Preserves all precision-sensitive layers
(audio_encoder, linear_attn, self_attn, shared_expert, router gates, embeddings,
lm_head, mtp) in lossless BF16.
"""
import gc
import json
import shutil
import time
from collections import defaultdict
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from vllm._custom_ops import scaled_fp4_quant

import argparse

_ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
_ap.add_argument("src", type=Path, help="BF16 checkpoint dir (fishaudio/realtime1-mini-thinker)")
_ap.add_argument("dst", type=Path, help="output dir for the NVFP4 W4A16 checkpoint")
_ARGS = _ap.parse_args()
SRC = _ARGS.src.expanduser()
DST = _ARGS.dst.expanduser()

FLOAT4_E2M1_MAX = 6.0
FLOAT8_E4M3_MAX = float(torch.finfo(torch.float8_e4m3fn).max)  # 448.0
MAX_SHARD_BYTES = 4_500_000_000  # ~4.5 GB per shard

QUANTIZATION_CONFIG = {
    "config_groups": {
        "group_0": {
            "input_activations": None,
            "output_activations": None,
            "targets": ["Linear"],
            "weights": {
                "actorder": None,
                "block_structure": None,
                "dynamic": False,
                "group_size": 16,
                "num_bits": 4,
                "observer": "minmax",
                "observer_kwargs": {},
                "strategy": "tensor_group",
                "symmetric": True,
                "type": "float",
            },
        }
    },
    "format": "nvfp4-pack-quantized",
    "ignore": [
        "re:.*audio_encoder.*",
        "re:.*linear_attn.*",
        "re:.*self_attn.*",
        "re:.*shared_expert.*",
        "re:.*mlp\\.gate$",
        "re:.*embed_tokens.*",
        "re:.*lm_head.*",
        "re:.*mtp.*",
    ],
    "quant_method": "compressed-tensors",
    "quantization_status": "compressed",
}


def verify_roundtrip(orig: torch.Tensor, packed: torch.Tensor, scales: torch.Tensor, inv_gs: float) -> float:
    e2m1_lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
    )
    lo = (packed & 0x0F).to(torch.int64)
    hi = ((packed >> 4) & 0x0F).to(torch.int64)
    n, k_half = packed.shape
    vals = torch.empty((n, k_half * 2), dtype=torch.float32)
    vals[:, 0::2] = e2m1_lut[lo]
    vals[:, 1::2] = e2m1_lut[hi]
    sc = scales.to(torch.float32).repeat_interleave(16, dim=1)
    deq = vals * sc * (1.0 / inv_gs)
    ref = orig.to(torch.float32)
    return float(torch.linalg.norm(deq - ref) / torch.linalg.norm(ref).clamp_min(1e-12))


@torch.inference_mode()
def quantize_experts_gpu(t_cpu: torch.Tensor, is_gate_up: bool):
    """Move whole [E, N, K] layer tensor to GPU once, quantize all E experts, return CPU tensors."""
    t_gpu = t_cpu.to(device="cuda", dtype=torch.bfloat16).contiguous()
    E, N, K = t_gpu.shape
    # Compute per-expert amax on GPU in one vectorized op
    amaxes = t_gpu.abs().amax(dim=(1, 2)).to(torch.float32).clamp_min(1e-12)
    inv_gs_all = (FLOAT4_E2M1_MAX * FLOAT8_E4M3_MAX) / amaxes  # [E] float32 on GPU

    packed_out = torch.empty((E, N, K // 2), dtype=torch.uint8, device="cuda")
    scale_out = torch.empty((E, N, K // 16), dtype=torch.float8_e4m3fn, device="cuda")

    for e in range(E):
        p, s = scaled_fp4_quant(t_gpu[e], inv_gs_all[e], is_sf_swizzled_layout=False)
        packed_out[e].copy_(p)
        scale_out[e].copy_(s)

    torch.cuda.synchronize()
    packed_cpu = packed_out.cpu()
    scale_cpu = scale_out.cpu()
    inv_gs_cpu = inv_gs_all.cpu()
    del t_gpu, amaxes, inv_gs_all, packed_out, scale_out
    torch.cuda.empty_cache()
    return packed_cpu, scale_cpu, inv_gs_cpu


def main() -> None:
    t0 = time.perf_counter()
    DST.mkdir(parents=True, exist_ok=True)
    for old in list(DST.glob("model-*.safetensors")) + list(DST.glob("tmp-shard-*.safetensors")):
        old.unlink()

    idx = json.loads((SRC / "model.safetensors.index.json").read_text())
    weight_map: dict[str, str] = idx["weight_map"]
    shard_to_keys: dict[str, list[str]] = defaultdict(list)
    for k, sf in weight_map.items():
        shard_to_keys[sf].append(k)

    out_shards: list[tuple[str, list[str]]] = []
    cur_tensors: dict[str, torch.Tensor] = {}
    cur_bytes = 0
    shard_idx = 0
    new_weight_map: dict[str, str] = {}
    total_out_bytes = 0
    verified_roundtrip = False
    one_f32 = torch.ones((1,), dtype=torch.float32)

    def flush_shard() -> None:
        nonlocal cur_tensors, cur_bytes, shard_idx, total_out_bytes
        if not cur_tensors:
            return
        shard_idx += 1
        tmp_name = f"tmp-shard-{shard_idx:05d}.safetensors"
        t_save = time.perf_counter()
        save_file(cur_tensors, str(DST / tmp_name))
        out_shards.append((tmp_name, list(cur_tensors.keys())))
        total_out_bytes += cur_bytes
        print(
            f"  flushed {tmp_name}: {len(cur_tensors)} tensors, {cur_bytes / 1e9:.2f} GB in {time.perf_counter() - t_save:.1f}s",
            flush=True,
        )
        cur_tensors = {}
        cur_bytes = 0
        gc.collect()

    def add_tensor(name: str, tensor: torch.Tensor) -> None:
        nonlocal cur_bytes
        nbytes = tensor.numel() * tensor.element_size()
        if cur_bytes + nbytes > MAX_SHARD_BYTES and cur_tensors:
            flush_shard()
        cur_tensors[name] = tensor.contiguous()
        cur_bytes += nbytes

    shards = sorted(shard_to_keys.keys())
    print(f"Quantizing {len(shards)} source shards from {SRC} -> {DST}", flush=True)
    quantized_experts = 0
    copied_tensors = 0

    for si, sf in enumerate(shards, 1):
        ts = time.perf_counter()
        sd = load_file(str(SRC / sf), device="cpu")
        for k in sorted(sd.keys()):
            t = sd[k]
            if k.endswith(".mlp.experts.gate_up_proj"):
                prefix = k[: -len("gate_up_proj")]
                E, two_inter, _ = t.shape
                inter = two_inter // 2
                # Quantize whole [E, 2*inter, hidden] together so gate & up share exact inv_gs per expert!
                p_all, s_all, inv_gs_all = quantize_experts_gpu(t, is_gate_up=True)
                if not verified_roundtrip:
                    err_g = verify_roundtrip(t[0, :inter, :], p_all[0, :inter, :], s_all[0, :inter, :], float(inv_gs_all[0].item()))
                    err_u = verify_roundtrip(t[0, inter:, :], p_all[0, inter:, :], s_all[0, inter:, :], float(inv_gs_all[0].item()))
                    print(f"  [ROUNDTRIP CHECK] {prefix}0.gate_proj rel_L2={err_g:.4f}, up_proj rel_L2={err_u:.4f}", flush=True)
                    assert err_g < 0.15 and err_u < 0.15
                    verified_roundtrip = True
                for e in range(E):
                    gs = inv_gs_all[e : e + 1].clone()
                    add_tensor(f"{prefix}{e}.gate_proj.weight_packed", p_all[e, :inter, :].clone())
                    add_tensor(f"{prefix}{e}.gate_proj.weight_scale", s_all[e, :inter, :].clone())
                    add_tensor(f"{prefix}{e}.gate_proj.weight_global_scale", gs)
                    add_tensor(f"{prefix}{e}.gate_proj.input_global_scale", one_f32.clone())
                    add_tensor(f"{prefix}{e}.up_proj.weight_packed", p_all[e, inter:, :].clone())
                    add_tensor(f"{prefix}{e}.up_proj.weight_scale", s_all[e, inter:, :].clone())
                    add_tensor(f"{prefix}{e}.up_proj.weight_global_scale", gs.clone())
                    add_tensor(f"{prefix}{e}.up_proj.input_global_scale", one_f32.clone())
                    quantized_experts += 1
                del p_all, s_all, inv_gs_all
            elif k.endswith(".mlp.experts.down_proj"):
                prefix = k[: -len("down_proj")]
                E = t.shape[0]
                p_all, s_all, inv_gs_all = quantize_experts_gpu(t, is_gate_up=False)
                for e in range(E):
                    gs = inv_gs_all[e : e + 1].clone()
                    add_tensor(f"{prefix}{e}.down_proj.weight_packed", p_all[e].clone())
                    add_tensor(f"{prefix}{e}.down_proj.weight_scale", s_all[e].clone())
                    add_tensor(f"{prefix}{e}.down_proj.weight_global_scale", gs)
                    add_tensor(f"{prefix}{e}.down_proj.input_global_scale", one_f32.clone())
                del p_all, s_all, inv_gs_all
            else:
                add_tensor(k, t.clone())
                copied_tensors += 1
        del sd
        gc.collect()
        print(f"[{si}/{len(shards)}] {sf} done in {time.perf_counter() - ts:.1f}s (experts={quantized_experts}, bf16_copied={copied_tensors})", flush=True)

    flush_shard()

    total_shards = len(out_shards)
    for i, (tmp_name, keys) in enumerate(out_shards, 1):
        final_name = f"model-{i:05d}-of-{total_shards:05d}.safetensors"
        (DST / tmp_name).rename(DST / final_name)
        for k in keys:
            new_weight_map[k] = final_name

    (DST / "model.safetensors.index.json").write_text(
        json.dumps(
            {"metadata": {"total_size": total_out_bytes}, "weight_map": new_weight_map},
            indent=2,
            sort_keys=True,
        )
    )

    for fname in ["chat_template.jinja", "tokenizer.json", "tokenizer_config.json", "LICENSE", "README.md"]:
        p = SRC / fname
        if p.exists():
            shutil.copy2(p, DST / fname)

    cfg = json.loads((SRC / "config.json").read_text())
    cfg["quantization_config"] = QUANTIZATION_CONFIG
    (DST / "config.json").write_text(json.dumps(cfg, indent=2))

    dt = time.perf_counter() - t0
    print(f"DONE in {dt:.1f}s | shards={total_shards} | tensors={len(new_weight_map)} | total={total_out_bytes / 1e9:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
