# ==============================================================================
# 中文概述：从 nfe-v1.1 表（15,206 行，118 列）整理 JMXDB v1.2（12,825 唯一单层，124 列）。
# English overview: Curate JMXDB v1.2 (12,825 unique monolayers, 124 columns) from the
#                   nfe-v1.1 table (15,206 rows, 118 columns).
#
# 核心步骤 / Key curation steps:
# 1. C2x（180° 上下翻转）去重：按规范无序面配对与堆垛键归并翻转等价对，仅保留总能更低的一条
#    （从 15,206 条移除 2,381 条物理等价翻转重复，保留 12,825 条唯一单层）。
# 2. 从实际 3D 弛豫结构核验真实结晶学 hollow 堆垛（T_fcc 位于对侧金属上方，T_hcp 位于核心 X 上方）。
# 3. 将金属体系（Is_Metal == True，占 99.56%）的涂抹伪带隙归零（Band_Gap_eV = 0.0）。
# 4. 追加 6 项严格 E(3)/翻转不变物理特征：ELF_Surface_Max、ELF_Surface_Min、ELF_Surface_Mean、
#    ELF_Surface_AbsDiff、Abs_Total_Mag_muB、Abs_Vacuum_Asymmetry_eV。
# 5. 校验 train / validation / test 的 Split_Group 严格互斥（10,297 / 1,266 / 1,262）。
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
from pymatgen.core import Structure


def canonical_inversion_key(row: pd.Series) -> tuple[Any, ...]:
    """Build a C2x (180-degree slab-inversion) invariant structural identity key.

    A 180-degree rotation around an in-plane axis swaps (Metal_Top, Termination_Top,
    Stacking_Top) with (Metal_Bottom, Termination_Bottom, Stacking_Bottom) while
    preserving the core element X_Element.
    """
    face_a = (
        str(row["Metal_Top"]).strip(),
        str(row["Termination_Top"]).strip(),
        str(row["Stacking_Top"]).strip(),
    )
    face_b = (
        str(row["Metal_Bottom"]).strip(),
        str(row["Termination_Bottom"]).strip(),
        str(row["Stacking_Bottom"]).strip(),
    )
    ordered_faces = tuple(sorted((face_a, face_b)))
    return (str(row["X_Element"]).strip(), ordered_faces[0], ordered_faces[1])


def verify_hollow_sites_from_structure(structure: Structure) -> tuple[str, str]:
    """Determine true crystallographic T_fcc / T_hcp hollow sites directly from 3D coordinates.

    Convention (standard MXene M2XT2 crystallography):
    - T_hcp: surface termination sits directly above the central X (C/N) atom in XY.
    - T_fcc: surface termination sits above the opposite-face transition metal M atom in XY.

    Returns (stacking_top, stacking_bottom) ordered by increasing z (bottom -> top).
    """
    frac = np.asarray(structure.frac_coords, dtype=np.float64)
    # Unwrap slab across the midpoint of the largest periodic z vacuum gap.
    z = frac[:, 2] % 1.0
    z_sorted = np.sort(z)
    gaps = np.diff(np.concatenate([z_sorted, [z_sorted[0] + 1.0]]))
    max_gap_idx = int(np.argmax(gaps))
    cut = (float(z_sorted[max_gap_idx]) + 0.5 * float(gaps[max_gap_idx])) % 1.0
    z_unwrapped = (z - cut) % 1.0
    z_centered = z_unwrapped - np.mean(z_unwrapped)

    symbols = [site.specie.symbol for site in structure]
    # Identify central X (C or N) atom near the slab center, then reference z to X.
    x_indices = [i for i, sym in enumerate(symbols) if sym in {"C", "N"}]
    if not x_indices:
        raise ValueError("Structure has no C or N core atom")
    x_idx = min(x_indices, key=lambda i: abs(z_centered[i]))
    z_rel_x = z_unwrapped - z_unwrapped[x_idx]
    x_xy = frac[x_idx, :2] % 1.0

    # Non-H, non-X atoms split into two metal layers (inner) and two termination anchors (outer).
    non_h_other = [i for i, sym in enumerate(symbols) if sym != "H" and i != x_idx]
    if len(non_h_other) < 4:
        raise ValueError(f"Expected >= 4 non-H non-X sites in M2XT2 slab, got {len(non_h_other)}")

    above_x = sorted([i for i in non_h_other if z_rel_x[i] > 0], key=lambda i: z_rel_x[i])
    below_x = sorted([i for i in non_h_other if z_rel_x[i] < 0], key=lambda i: -z_rel_x[i])
    if len(above_x) < 2 or len(below_x) < 2:
        raise ValueError("Could not partition inner metal and outer termination layers on both faces")

    m_top_idx, t_top_idx = above_x[0], above_x[1]
    m_bot_idx, t_bot_idx = below_x[0], below_x[1]

    def xy_dist(p: np.ndarray, q: np.ndarray) -> float:
        d = (p - q + 0.5) % 1.0 - 0.5
        cart = d @ structure.lattice.matrix[:2, :2]
        return float(np.linalg.norm(cart))

    def classify_site(t_idx: int, opp_m_idx: int) -> str:
        d_x = xy_dist(frac[t_idx, :2] % 1.0, x_xy)
        d_opp_m = xy_dist(frac[t_idx, :2] % 1.0, frac[opp_m_idx, :2] % 1.0)
        return "T_hcp" if d_x < d_opp_m else "T_fcc"

    return classify_site(t_top_idx, m_bot_idx), classify_site(t_bot_idx, m_top_idx)


def append_e3_invariant_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Append the six strictly E(3)-invariant / slab-inversion-invariant observables."""
    out = frame.copy()
    elf_top = pd.to_numeric(out["ELF_Surface_Top_Mean"], errors="coerce")
    elf_bot = pd.to_numeric(out["ELF_Surface_Bottom_Mean"], errors="coerce")
    out["ELF_Surface_Max"] = np.maximum(elf_top, elf_bot)
    out["ELF_Surface_Min"] = np.minimum(elf_top, elf_bot)
    out["ELF_Surface_Mean"] = 0.5 * (elf_top + elf_bot)
    out["ELF_Surface_AbsDiff"] = np.abs(elf_top - elf_bot)
    out["Abs_Total_Mag_muB"] = np.abs(pd.to_numeric(out["Total_Mag_muB"], errors="coerce"))
    out["Abs_Vacuum_Asymmetry_eV"] = np.abs(
        pd.to_numeric(out["Vacuum_Potential_Asymmetry_eV"], errors="coerce")
    )
    return out


def zero_metallic_band_gaps(frame: pd.DataFrame) -> pd.DataFrame:
    """Set smeared DFT pseudo-band-gaps to 0.0 eV for metallic monolayers (Is_Metal == True)."""
    out = frame.copy()
    is_metal = out["Is_Metal"].astype(str).str.strip().str.lower().isin({"true", "1", "yes"})
    out.loc[is_metal, "Band_Gap_eV"] = 0.0
    return out


def deduplicate_c2x_inversions(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Remove 180-degree C2x slab-inversion duplicates, keeping the lower-energy entry."""
    work = frame.copy()
    work["_c2x_key"] = [canonical_inversion_key(row) for _, row in work.iterrows()]
    work["_energy_sort"] = pd.to_numeric(work["Total_Energy_eV"], errors="coerce").fillna(np.inf)
    work = work.sort_values(
        by=["_c2x_key", "_energy_sort", "Structure_Name"],
        ascending=[True, True, True],
        kind="mergesort",
    )
    before = len(work)
    dedup = work.drop_duplicates(subset=["_c2x_key"], keep="first").drop(
        columns=["_c2x_key", "_energy_sort"]
    )
    dedup = dedup.sort_index().reset_index(drop=True)
    return dedup, before - len(dedup)


def curate_jmxdb_v1_2(
    input_csv: Path,
    output_csv: Path,
    *,
    structure_root: Path | None = None,
    summary_json: Path | None = None,
) -> dict[str, Any]:
    """Run full JMXDB v1.1 -> v1.2 curation and return a verification summary."""
    raw = pd.read_csv(input_csv)
    dedup, removed_duplicates = deduplicate_c2x_inversions(raw)
    curated = zero_metallic_band_gaps(dedup)
    curated = append_e3_invariant_columns(curated)

    verified_stackings = 0
    if structure_root is not None:
        new_top: list[str] = []
        new_bot: list[str] = []
        for _, row in curated.iterrows():
            rel = Path(str(row["File_Path"]))
            candidates = [
                structure_root / rel,
                structure_root / "data" / rel.name,
                input_csv.parent / "data" / rel.name,
            ]
            struct_path = next((p for p in candidates if p.is_file()), None)
            if struct_path is not None:
                s_top, s_bot = verify_hollow_sites_from_structure(Structure.from_file(struct_path))
                new_top.append(s_top)
                new_bot.append(s_bot)
                verified_stackings += 1
            else:
                new_top.append(str(row["Stacking_Top"]))
                new_bot.append(str(row["Stacking_Bottom"]))
        curated["Stacking_Top"] = new_top
        curated["Stacking_Bottom"] = new_bot

    # Verify strict group-disjointness across train / validation / test splits.
    split_groups = {
        split: set(grp["Split_Group"].astype(str))
        for split, grp in curated.groupby(curated["Suggested_Split"].astype(str).str.lower())
    }
    split_names = sorted(split_groups)
    for i, left in enumerate(split_names):
        for right in split_names[i + 1 :]:
            overlap = split_groups[left] & split_groups[right]
            if overlap:
                raise RuntimeError(f"Split_Group leakage between {left} and {right}: {len(overlap)}")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    curated.to_csv(output_csv, index=False)

    summary = {
        "schema": "jmxdb-v1.2",
        "input_rows": int(len(raw)),
        "removed_c2x_duplicates": int(removed_duplicates),
        "unique_rows": int(len(curated)),
        "columns": int(curated.shape[1]),
        "verified_3d_stackings": int(verified_stackings),
        "split_counts": {
            str(k): int(v)
            for k, v in curated["Suggested_Split"].astype(str).str.lower().value_counts().items()
        },
        "split_group_counts": {k: len(v) for k, v in split_groups.items()},
        "label_counts": {
            str(k): int(v)
            for k, v in curated["NFE_Pseudo_Label"].astype(str).str.lower().value_counts().items()
        },
    }
    if summary_json is not None:
        summary_json.parent.mkdir(parents=True, exist_ok=True)
        summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Curate deduplicated JMXDB v1.2 (12,825 unique slabs, 124 columns) from v1.1."
    )
    parser.add_argument("--input", type=Path, required=True, help="Input v1.1 CSV table.")
    parser.add_argument("--output", type=Path, required=True, help="Output JMXDB v1.2 CSV path.")
    parser.add_argument(
        "--structure-root",
        type=Path,
        default=None,
        help="Optional root containing .vasp structures to verify crystallographic T_fcc/T_hcp.",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=None,
        help="Optional JSON summary output path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = curate_jmxdb_v1_2(
        args.input,
        args.output,
        structure_root=args.structure_root,
        summary_json=args.summary,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
