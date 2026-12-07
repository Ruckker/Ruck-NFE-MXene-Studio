# ==============================================================================
# 中文概述：模板检索后的强几何基线工具（成分晶格参数 a 缩放与固定 c 轴面内 XY-Cell CHGNet 弛豫）。
# English overview: Strong post-retrieval geometric baselines for 2D MXene inverse design
#                   (compositional lattice-a scaling via Ridge/MLP and c-frozen XY-cell CHGNet).
#
# 研究背景 / Context:
#   在受限二维 MXene 表面流形上，一旦目标条件模板检索确定化学计量与 hollow 堆垛，残余几何误差
#   主要由面内六方晶格常数 a 主导。本模块提供纯 NumPy/PyTorch 实现的成分晶格缩放基线
#   （Comp.-a Ridge 与 Comp.-a MLP，无 scikit-learn 依赖）以及 ASE 固定 c 轴面内变胞弛豫
#   （XY-Cell CHGNet），用于与 SurfaceAwareTemplateFlow + 流形投影做公平对照。
#
# Author: Ruck
# Updated: 2026-12-07 Asia/Shanghai
# ==============================================================================

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pymatgen.core import Lattice, Structure


def composition_feature_matrix(
    frame: pd.DataFrame,
    vocab: dict[str, list[str]] | None = None,
) -> tuple[np.ndarray, dict[str, list[str]]]:
    """Build deterministic one-hot feature matrix over (Metal_Top/Bottom, X, Term, Stacking)."""
    if vocab is None:
        metals = sorted(
            set(frame["Metal_Top"].astype(str)).union(set(frame["Metal_Bottom"].astype(str)))
        )
        cores = sorted(set(frame["X_Element"].astype(str)))
        terms = sorted(
            set(frame["Termination_Top"].astype(str)).union(
                set(frame["Termination_Bottom"].astype(str))
            )
        )
        stacks = sorted(
            set(frame["Stacking_Top"].astype(str)).union(set(frame["Stacking_Bottom"].astype(str)))
        )
        vocab = {"metals": metals, "cores": cores, "terms": terms, "stacks": stacks}

    m_idx = {k: i for i, k in enumerate(vocab["metals"])}
    x_idx = {k: i for i, k in enumerate(vocab["cores"])}
    t_idx = {k: i for i, k in enumerate(vocab["terms"])}
    s_idx = {k: i for i, k in enumerate(vocab["stacks"])}
    dim = len(m_idx) + len(x_idx) + len(t_idx) + len(s_idx)

    X = np.zeros((len(frame), dim), dtype=np.float64)
    off_x = len(m_idx)
    off_t = off_x + len(x_idx)
    off_s = off_t + len(t_idx)

    for row_i, (_, row) in enumerate(frame.iterrows()):
        for col in ("Metal_Top", "Metal_Bottom"):
            k = str(row[col])
            if k in m_idx:
                X[row_i, m_idx[k]] += 0.5
        xk = str(row["X_Element"])
        if xk in x_idx:
            X[row_i, off_x + x_idx[xk]] = 1.0
        for col in ("Termination_Top", "Termination_Bottom"):
            k = str(row[col])
            if k in t_idx:
                X[row_i, off_t + t_idx[k]] += 0.5
        for col in ("Stacking_Top", "Stacking_Bottom"):
            k = str(row[col])
            if k in s_idx:
                X[row_i, off_s + s_idx[k]] += 0.5
    return X, vocab


def fit_closed_form_ridge(X: np.ndarray, y: np.ndarray, alpha: float = 1.0) -> tuple[np.ndarray, float]:
    """Fit L2-regularized linear regression w = (X^T X + alpha I)^-1 X^T y."""
    x_mean = X.mean(axis=0)
    y_mean = float(y.mean())
    xc = X - x_mean
    yc = y - y_mean
    reg = float(alpha) * np.eye(xc.shape[1], dtype=np.float64)
    w = np.linalg.solve(xc.T @ xc + reg, xc.T @ yc)
    bias = y_mean - float(x_mean @ w)
    return w, bias


def fit_lattice_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    *,
    hidden: int = 64,
    epochs: int = 400,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    seed: int = 2026,
) -> nn.Module:
    """Fit a compact 2-layer SiLU MLP predicting hexagonal in-plane lattice constant a (A)."""
    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Linear(X_train.shape[1], hidden),
        nn.SiLU(),
        nn.Linear(hidden, hidden),
        nn.SiLU(),
        nn.Linear(hidden, 1),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    xt = torch.tensor(X_train, dtype=torch.float32)
    yt = torch.tensor(y_train, dtype=torch.float32).unsqueeze(-1)
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = nn.functional.mse_loss(model(xt), yt)
        loss.backward()
        opt.step()
    model.eval()
    return model


def rescale_inplane_lattice_a(structure: Structure, target_a: float) -> Structure:
    """Isotropically rescale in-plane (a, b) vectors to target_a while holding c fixed."""
    mat = np.asarray(structure.lattice.matrix, dtype=np.float64).copy()
    current_a = float(np.linalg.norm(mat[0, :2]))
    if current_a <= 1e-8:
        raise ValueError("Invalid in-plane lattice vector length")
    scale = float(target_a) / current_a
    mat[0, :2] *= scale
    mat[1, :2] *= scale
    return Structure(
        Lattice(mat),
        list(structure.species),
        np.asarray(structure.frac_coords, dtype=np.float64).copy(),
        coords_are_cartesian=False,
        to_unit_cell=True,
    )


def relax_xy_cell_fixed_c(
    structure: Structure,
    calculator: Any,
    *,
    fmax: float = 0.05,
    steps: int = 150,
) -> Structure:
    """Relax ionic positions and in-plane (xx, yy, xy) strain while freezing c = 30 A."""
    from ase.filters import ExpCellFilter
    from ase.optimize import FIRE
    from pymatgen.io.ase import AseAtomsAdaptor

    atoms = AseAtomsAdaptor.get_atoms(structure)
    atoms.calc = calculator
    # Mask order in ASE Voigt stress: [xx, yy, zz, yz, xz, xy] -> freeze zz, yz, xz.
    filtered = ExpCellFilter(atoms, mask=[True, True, False, False, False, True])
    opt = FIRE(filtered, logfile=None)
    opt.run(fmax=fmax, steps=steps)
    return AseAtomsAdaptor.get_structure(atoms)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate compositional lattice-a Ridge and MLP predictors on JMXDB splits."
    )
    parser.add_argument("--table", type=Path, required=True, help="JMXDB CSV table.")
    parser.add_argument("--alpha", type=float, default=1.0, help="Ridge regularization.")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON summary output.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.table)
    train_df = df[df["Suggested_Split"].astype(str).str.lower() == "train"].reset_index(drop=True)
    test_df = df[df["Suggested_Split"].astype(str).str.lower() == "test"].reset_index(drop=True)

    X_tr, vocab = composition_feature_matrix(train_df)
    X_te, _ = composition_feature_matrix(test_df, vocab=vocab)
    y_tr = train_df["Lattice_a_A"].to_numpy(dtype=np.float64)
    y_te = test_df["Lattice_a_A"].to_numpy(dtype=np.float64)

    w, b = fit_closed_form_ridge(X_tr, y_tr, alpha=args.alpha)
    pred_ridge = X_te @ w + b
    mlp = fit_lattice_mlp(X_tr, y_tr)
    with torch.no_grad():
        pred_mlp = mlp(torch.tensor(X_te, dtype=torch.float32)).squeeze(-1).numpy()

    report = {
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "ridge_test_mae_A": float(np.mean(np.abs(pred_ridge - y_te))),
        "ridge_test_rel_err_pct": float(100.0 * np.mean(np.abs(pred_ridge - y_te) / y_te)),
        "mlp_test_mae_A": float(np.mean(np.abs(pred_mlp - y_te))),
        "mlp_test_rel_err_pct": float(100.0 * np.mean(np.abs(pred_mlp - y_te) / y_te)),
    }
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
