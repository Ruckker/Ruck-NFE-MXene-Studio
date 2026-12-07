# ==============================================================================
# 中文概述：同实现 GPU 推理时延与前向显存开销基准测试（32v / 64v / 128v / 192v）。
# English overview: Matched-implementation GPU inference latency and forward peak
#                   memory profiler across NFE-SVNet vector widths (32v-192v).
#
# 说明 / Notes:
#   在固定测试集批大小（默认 96）与 FP32+TF32 精度下，对比不同向量通道宽度（vector_dim）
#   的同实现推理耗时与额外前向显存峰值（peak allocated - baseline model memory），
#   排除实现差异干扰，直接量化 192v -> 64v 压缩带来的硬件加速与显存收益。
#
# Author: Ruck
# Updated: 2026-12-07 Asia/Shanghai
# ==============================================================================

from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from nfe_model.data import (
    NFEDataset,
    REGRESSION_TARGETS_V1_2,
    collate_graphs,
    move_batch,
    robust_normalizers,
    split_indices,
    torch_load_compat,
)
from nfe_model.model import PeriodicNFEModel


@torch.no_grad()
def profile_model_forward(
    model: torch.nn.Module,
    batches: list[dict[str, Any]],
    device: torch.device,
    *,
    warmup: int = 20,
    repeats: int = 11,
) -> dict[str, float]:
    """Measure median full-split latency (ms) and forward peak GPU memory overhead (MB)."""
    model.eval()
    gpu_batches = [move_batch(b, device) for b in batches]
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        baseline_bytes = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    else:
        baseline_bytes = 0

    for _ in range(warmup):
        for batch in gpu_batches:
            _ = model(batch)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    latencies_ms: list[float] = []
    for _ in range(repeats):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for batch in gpu_batches:
            _ = model(batch)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    peak_extra_mb = (
        float(max(0, torch.cuda.max_memory_allocated(device) - baseline_bytes)) / (1024.0**2)
        if device.type == "cuda"
        else 0.0
    )
    return {
        "median_latency_ms": float(statistics.median(latencies_ms)),
        "min_latency_ms": float(min(latencies_ms)),
        "max_latency_ms": float(max(latencies_ms)),
        "forward_extra_memory_mb": peak_extra_mb,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Profile NFE-SVNet GPU latency/memory vs vector_dim.")
    parser.add_argument("--cache", type=Path, required=True, help="Prebuilt graph cache .pt file.")
    parser.add_argument("--widths", type=int, nargs="+", default=[32, 64, 128, 192])
    parser.add_argument("--hidden-dim", type=int, default=192)
    parser.add_argument("--num-layers", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=11)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    cache = torch_load_compat(args.cache)
    records = cache["records"]
    splits = split_indices(records)
    normalizers = robust_normalizers(records, splits["train"])
    test_loader = DataLoader(
        NFEDataset(records, splits["test"], normalizers),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_graphs,
    )
    batches = list(test_loader)

    results: list[dict[str, Any]] = []
    for width in args.widths:
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        model = PeriodicNFEModel(
            hidden_dim=args.hidden_dim,
            vector_dim=int(width),
            num_layers=args.num_layers,
            num_rbf=48,
            cutoff=6.0,
            dropout=0.12,
            global_features=0,
            num_regression_targets=len(REGRESSION_TARGETS_V1_2),
        ).to(device)
        stats = profile_model_forward(
            model, batches, device, warmup=args.warmup, repeats=args.repeats
        )
        results.append(
            {
                "variant": f"NFE-SVNet ({args.hidden_dim}s/{width}v)",
                "vector_dim": int(width),
                "parameters": int(model.parameter_count()),
                **stats,
            }
        )
        del model

    payload = {
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "n_test_structures": int(len(splits["test"])),
        "batch_size": int(args.batch_size),
        "results": results,
    }
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
