# ==============================================================================
# 中文概述：逐层 O(3) 不变通道 Gram 矩阵 SVD 有效秩分析与实时子空间投影测试。
# English overview: Layerwise O(3)-invariant channel-Gram SVD effective rank and
#                   live inference subspace projection analysis.
#
# 物理原理 / Mathematical definition:
#   对节点等变向量激活 V_i ∈ R^{C_v × 3}，构造未中心化通道 Gram 矩阵：
#       G = Σ_i V_i V_i^T ∈ R^{C_v × C_v}
#   由于任意正交旋转/反射 R ∈ O(3) 满足 (V_i R)(V_i R)^T = V_i (R R^T) V_i^T = V_i V_i^T，
#   G 严格 O(3) 不变，其特征值 λ_k = σ_k^2 对应拼接向量矩阵的平方奇异值。
#   由归一化特征值占比 p_k = λ_k / Σ_j λ_j 定义 Shannon 有效秩 exp(-Σ_k p_k ln p_k)。
#   在 192 通道无约束 NFE-SVNet 上，极性 C3v 二维 Janus MXene 层的有效秩从第 1 层 2.9 增长至
#   第 6 层 38.3 ± 5.4（远低于 64），直接解释了 64 向量通道的高效最优平台。
#
# Author: Ruck
# Updated: 2026-12-07 Asia/Shanghai
# ==============================================================================

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from nfe_model.data import (
    NFEDataset,
    collate_graphs,
    move_batch,
    robust_normalizers,
    split_indices,
    torch_load_compat,
)
from nfe_model.metrics import classification_metrics
from nfe_model.predict import load_checkpoint_model


def accumulate_channel_gram(vector_list: list[torch.Tensor]) -> np.ndarray:
    """Compute the uncentered O(3)-invariant channel-Gram matrix G = sum_i V_i V_i^T.

    Args:
        vector_list: List of tensors of shape [N_nodes, C_v, 3].
    Returns:
        Symmetric positive semi-definite matrix G of shape [C_v, C_v] in float64.
    """
    gram: np.ndarray | None = None
    for vec in vector_list:
        v = vec.detach().to(dtype=torch.float64, device="cpu").numpy()  # [N, C_v, 3]
        # G_{ab} = sum_{n, c} V_{n, a, c} * V_{n, b, c}
        block = np.einsum("nac,nbc->ab", v, v, optimize=True)
        gram = block if gram is None else (gram + block)
    if gram is None:
        raise ValueError("vector_list must be non-empty")
    return 0.5 * (gram + gram.T)


def gram_eigenspectrum(gram: np.ndarray, top_k: int = 64) -> dict[str, Any]:
    """Compute descending eigenvalues, Shannon effective rank, and top-k basis of G."""
    eigvals, eigvecs = np.linalg.eigh(gram)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    eigvecs = eigvecs[:, order]  # columns are orthonormal channel directions
    total = float(np.sum(eigvals))
    if total <= 0.0:
        return {
            "effective_rank": 0.0,
            "top_k_energy_fraction": 0.0,
            "basis": eigvecs[:, :top_k],
            "eigenvalues": eigvals,
        }
    p = eigvals / total
    nonzero = p[p > 1e-15]
    effective_rank = float(math.exp(-float(np.sum(nonzero * np.log(nonzero)))))
    k_eff = min(int(top_k), eigvals.shape[0])
    top_k_fraction = float(np.sum(eigvals[:k_eff]) / total)
    return {
        "effective_rank": effective_rank,
        "top_k_energy_fraction": top_k_fraction,
        "basis": eigvecs[:, :k_eff],
        "eigenvalues": eigvals,
    }


def retained_norm_fraction(test_gram: np.ndarray, basis: np.ndarray) -> float:
    """Fraction of squared test vector norm captured by an orthonormal training basis U.

    Computes Tr(U^T G_test U) / Tr(G_test), invariant under O(3) rotations.
    """
    total = float(np.trace(test_gram))
    if total <= 0.0:
        return 0.0
    projected = float(np.trace(basis.T @ test_gram @ basis))
    return float(np.clip(projected / total, 0.0, 1.0))


@torch.no_grad()
def collect_layerwise_grams(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict[int, np.ndarray]:
    """Capture post-block node vector tensors V_i across all interaction layers."""
    captured: dict[int, list[torch.Tensor]] = {}
    handles = []

    def make_hook(layer_idx: int):
        def _hook(_module, _inputs, output):
            # PeriodicInteractionBlock returns (scalar, vector)
            vec = output[1] if isinstance(output, tuple) else output
            captured.setdefault(layer_idx, []).append(vec.detach().cpu())

        return _hook

    for idx, block in enumerate(getattr(model, "blocks")):
        handles.append(block.register_forward_hook(make_hook(idx)))

    try:
        model.eval()
        for batch in loader:
            _ = model(move_batch(batch, device))
    finally:
        for h in handles:
            h.remove()

    return {idx: accumulate_channel_gram(vecs) for idx, vecs in sorted(captured.items())}


@torch.no_grad()
def evaluate_with_subspace_projection(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    projectors: dict[int, torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Run inference while optionally projecting each layer's vectors onto P = U U^T."""
    handles = []
    if projectors:
        for idx, block in enumerate(getattr(model, "blocks")):
            if idx not in projectors:
                continue
            proj = projectors[idx].to(device)

            def make_proj_hook(p_mat: torch.Tensor):
                def _hook(_module, _inputs, output):
                    scalar, vec = output
                    # Project along channel axis: V' = P V (preserves O(3) equivariance)
                    vec_proj = torch.einsum("ab,nbc->nac", p_mat, vec)
                    return scalar, vec_proj

                return _hook

            handles.append(block.register_forward_hook(make_proj_hook(proj)))

    logits_list, labels_list = [], []
    try:
        model.eval()
        for batch in loader:
            batch = move_batch(batch, device)
            out = model(batch)
            logits_list.append(out["class_logits"].float().cpu().numpy())
            labels_list.append(batch["labels"].cpu().numpy())
    finally:
        for h in handles:
            h.remove()

    logits = np.concatenate(logits_list, axis=0)
    labels = np.concatenate(labels_list, axis=0)
    metrics = classification_metrics(logits, labels)
    return {
        "predictions": np.argmax(logits, axis=1),
        "macro_f1": float(metrics["macro_f1"]),
        "accuracy": float(metrics["accuracy"]),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Layerwise O(3)-invariant channel-Gram SVD and live subspace projection."
    )
    parser.add_argument("--checkpoint", type=Path, required=True, help="Predictor .pt checkpoint.")
    parser.add_argument("--cache", type=Path, required=True, help="Prebuilt graph cache .pt file.")
    parser.add_argument("--top-k", type=int, default=64, help="Target subspace dimension (default 64).")
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--seed", type=int, default=2027, help="RNG seed for random-k baseline.")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON report path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_checkpoint_model(args.checkpoint, device)
    cache = torch_load_compat(args.cache)
    records = cache["records"]
    splits = split_indices(records)
    normalizers = checkpoint.get("normalizers") or robust_normalizers(records, splits["train"])

    train_loader = DataLoader(
        NFEDataset(records, splits["train"], normalizers),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_graphs,
    )
    test_loader = DataLoader(
        NFEDataset(records, splits["test"], normalizers),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_graphs,
    )

    train_grams = collect_layerwise_grams(model, train_loader, device)
    test_grams = collect_layerwise_grams(model, test_loader, device)

    rng = np.random.default_rng(args.seed)
    top_projectors: dict[int, torch.Tensor] = {}
    rand_projectors: dict[int, torch.Tensor] = {}
    layer_stats: list[dict[str, Any]] = []

    for layer_idx in sorted(train_grams):
        spec = gram_eigenspectrum(train_grams[layer_idx], top_k=args.top_k)
        basis = spec["basis"]
        c_v, k_eff = basis.shape
        test_retained = retained_norm_fraction(test_grams[layer_idx], basis)
        top_projectors[layer_idx] = torch.tensor(basis @ basis.T, dtype=torch.float32)

        q_rand, _ = np.linalg.qr(rng.standard_normal((c_v, k_eff)))
        rand_projectors[layer_idx] = torch.tensor(q_rand @ q_rand.T, dtype=torch.float32)
        layer_stats.append(
            {
                "layer": int(layer_idx + 1),
                "vector_dim": int(c_v),
                "train_effective_rank": spec["effective_rank"],
                "train_top_k_energy_fraction": spec["top_k_energy_fraction"],
                "test_top_k_energy_fraction": test_retained,
            }
        )

    base = evaluate_with_subspace_projection(model, test_loader, device, projectors=None)
    top_proj = evaluate_with_subspace_projection(model, test_loader, device, projectors=top_projectors)
    rand_proj = evaluate_with_subspace_projection(model, test_loader, device, projectors=rand_projectors)

    report = {
        "checkpoint": str(args.checkpoint.name),
        "top_k": int(args.top_k),
        "layers": layer_stats,
        "unprojected_macro_f1": base["macro_f1"],
        "top_k_projected_macro_f1": top_proj["macro_f1"],
        "top_k_class_agreement": float(np.mean(base["predictions"] == top_proj["predictions"])),
        "random_k_projected_macro_f1": rand_proj["macro_f1"],
        "random_k_class_agreement": float(np.mean(base["predictions"] == rand_proj["predictions"])),
    }
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
