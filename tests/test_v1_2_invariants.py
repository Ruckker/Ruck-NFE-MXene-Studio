# ==============================================================================
# 中文概述：JMXDB v1.2 数据整理、严格 E(3) 目标、Gram-SVD 与自适应共形 UQ 单元测试。
# English overview: Unit tests for JMXDB v1.2 curation, E(3)-invariant target schema,
#                   channel-Gram SVD invariance, adaptive conformal UQ, and lattice scaling.
#
# Author: Ruck
# Updated: 2026-12-07 Asia/Shanghai
# ==============================================================================

from __future__ import annotations

import importlib.util
import math
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pymatgen.core import Lattice, Structure

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from nfe_model.data import (  # noqa: E402
    REGRESSION_TARGETS,
    REGRESSION_TARGETS_V1_2,
    get_regression_targets,
    row_targets,
    target_specs_from_checkpoint,
)


def _load_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


curate_mod = _load_module("curate_jmxdb_v1_2", "data_tools/curate_jmxdb_v1_2.py")
svd_mod = _load_module("analyze_vector_subspace_svd", "training/audits/analyze_vector_subspace_svd.py")
uq_mod = _load_module("adaptive_conformal_uq", "training/audits/adaptive_conformal_uq.py")
lat_mod = _load_module(
    "benchmark_generator_lattice_baselines",
    "training/audits/benchmark_generator_lattice_baselines.py",
)


class TestV12InvariantsAndAudits(unittest.TestCase):
    def test_v12_target_schema_and_checkpoint_roundtrip(self) -> None:
        self.assertEqual(len(REGRESSION_TARGETS), 10)
        self.assertEqual(len(REGRESSION_TARGETS_V1_2), 10)
        self.assertEqual(get_regression_targets("v1_1"), REGRESSION_TARGETS)
        self.assertEqual(get_regression_targets("v1_2"), REGRESSION_TARGETS_V1_2)
        names = [s.name for s in REGRESSION_TARGETS_V1_2]
        self.assertIn("Abs_Total_Mag_muB", names)
        self.assertIn("ELF_Surface_Max", names)
        self.assertIn("ELF_Surface_Min", names)
        self.assertNotIn("Band_Gap_eV", names)

        ckpt = {"target_specs": [s.__dict__ for s in REGRESSION_TARGETS_V1_2]}
        self.assertEqual(target_specs_from_checkpoint(ckpt), REGRESSION_TARGETS_V1_2)
        self.assertEqual(target_specs_from_checkpoint({}), REGRESSION_TARGETS)

        row = pd.Series(
            {
                "NFE_Pseudo_Score": 0.85,
                "NFE_Energy_Relative_EF_eV": -0.05,
                "NFE_Atomic_Projection_Total": 0.18,
                "NFE_Effective_Mass_Geomean_me": 0.90,
                "NFE_Parabolic_R2_KG": 0.99,
                "NFE_Parabolic_R2_GM": 0.98,
                "Work_Function_Mean_eV": 2.40,
                "Work_Function_Reliable": False,
                "Abs_Total_Mag_muB": 2.0,
                "DOS_at_EF_per_Atom": 0.45,
                "ELF_Surface_Max": 0.025,
                "ELF_Surface_Min": 0.002,
                "Charge_Surface_Total_Fraction": 1e-3,
                "NFE_Pseudo_Label": "high",
            }
        )
        vals, mask, label = row_targets(row, target_specs=REGRESSION_TARGETS_V1_2)
        self.assertEqual(label, 2)
        self.assertFalse(bool(mask[4]))  # Work_Function_Reliable == False masked
        self.assertAlmostEqual(float(vals[5]), math.log1p(2.0), places=5)
        self.assertAlmostEqual(float(vals[7]), 0.025, places=6)

    def test_c2x_deduplication_and_e3_columns(self) -> None:
        df = pd.DataFrame(
            [
                {
                    "Structure_Name": "A_flip1",
                    "Metal_Top": "Zr",
                    "Metal_Bottom": "Ta",
                    "X_Element": "C",
                    "Termination_Top": "OH",
                    "Termination_Bottom": "Cl",
                    "Stacking_Top": "T_fcc",
                    "Stacking_Bottom": "T_hcp",
                    "Total_Energy_eV": -50.10,
                    "Is_Metal": True,
                    "Band_Gap_eV": 0.04,
                    "ELF_Surface_Top_Mean": 0.030,
                    "ELF_Surface_Bottom_Mean": 0.005,
                    "Total_Mag_muB": -1.85,
                    "Vacuum_Potential_Asymmetry_eV": -1.62,
                },
                {
                    "Structure_Name": "A_flip2",
                    "Metal_Top": "Ta",
                    "Metal_Bottom": "Zr",
                    "X_Element": "C",
                    "Termination_Top": "Cl",
                    "Termination_Bottom": "OH",
                    "Stacking_Top": "T_hcp",
                    "Stacking_Bottom": "T_fcc",
                    "Total_Energy_eV": -50.25,
                    "Is_Metal": True,
                    "Band_Gap_eV": 0.05,
                    "ELF_Surface_Top_Mean": 0.005,
                    "ELF_Surface_Bottom_Mean": 0.030,
                    "Total_Mag_muB": 1.85,
                    "Vacuum_Potential_Asymmetry_eV": 1.62,
                },
                {
                    "Structure_Name": "Semi_1",
                    "Metal_Top": "Sc",
                    "Metal_Bottom": "Sc",
                    "X_Element": "C",
                    "Termination_Top": "F",
                    "Termination_Bottom": "F",
                    "Stacking_Top": "T_fcc",
                    "Stacking_Bottom": "T_fcc",
                    "Total_Energy_eV": -40.00,
                    "Is_Metal": False,
                    "Band_Gap_eV": 0.62,
                    "ELF_Surface_Top_Mean": 0.004,
                    "ELF_Surface_Bottom_Mean": 0.004,
                    "Total_Mag_muB": 0.0,
                    "Vacuum_Potential_Asymmetry_eV": 0.0,
                },
            ]
        )
        dedup, removed = curate_mod.deduplicate_c2x_inversions(df)
        self.assertEqual(removed, 1)
        self.assertEqual(len(dedup), 2)
        self.assertIn("A_flip2", set(dedup["Structure_Name"]))  # lower energy kept

        curated = curate_mod.append_e3_invariant_columns(curate_mod.zero_metallic_band_gaps(dedup))
        row_a = curated[curated["Structure_Name"] == "A_flip2"].iloc[0]
        row_s = curated[curated["Structure_Name"] == "Semi_1"].iloc[0]
        self.assertEqual(float(row_a["Band_Gap_eV"]), 0.0)
        self.assertAlmostEqual(float(row_s["Band_Gap_eV"]), 0.62, places=6)
        self.assertAlmostEqual(float(row_a["ELF_Surface_Max"]), 0.030, places=6)
        self.assertAlmostEqual(float(row_a["ELF_Surface_Min"]), 0.005, places=6)
        self.assertAlmostEqual(float(row_a["Abs_Total_Mag_muB"]), 1.85, places=6)

    def test_verify_hollow_sites_from_3d_structure(self) -> None:
        # Construct hexagonal M2XT2 slab with Top T above opposite M (T_fcc) and Bot T above C (T_hcp).
        lat = Lattice.hexagonal(3.15, 30.0)
        species = ["C", "Zr", "Ta", "Cl", "O", "H"]
        frac = [
            [0.0, 0.0, 0.500],          # C core
            [1 / 3, 2 / 3, 0.540],      # M_top
            [2 / 3, 1 / 3, 0.460],      # M_bot
            [2 / 3, 1 / 3, 0.585],      # T_top directly above M_bot -> T_fcc
            [0.0, 0.0, 0.415],          # T_bot directly above C -> T_hcp
            [0.0, 0.0, 0.382],          # H attached to O
        ]
        struct = Structure(lat, species, frac, coords_are_cartesian=False)
        s_top, s_bot = curate_mod.verify_hollow_sites_from_structure(struct)
        self.assertEqual((s_top, s_bot), ("T_fcc", "T_hcp"))

        # Verify invariance even when the slab straddles the periodic z = 0/1 boundary.
        frac_wrapped = [[a, b, (c + 0.5) % 1.0] for a, b, c in frac]
        struct_wrapped = Structure(lat, species, frac_wrapped, coords_are_cartesian=False)
        self.assertEqual(
            curate_mod.verify_hollow_sites_from_structure(struct_wrapped),
            ("T_fcc", "T_hcp"),
        )

    def test_gram_svd_o3_invariance_and_rank(self) -> None:
        rng = np.random.default_rng(42)
        # Rank-4 latent signal embedded in 32 vector channels across 50 atoms
        basis_true, _ = np.linalg.qr(rng.standard_normal((32, 4)))
        coeffs = rng.standard_normal((50, 4, 3))
        v_raw = np.einsum("ck,nkd->ncd", basis_true, coeffs)

        # Random improper orthogonal matrix R in O(3) (det = -1)
        q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
        q[:, 0] *= -1.0
        v_rot = np.einsum("ncd,de->nce", v_raw, q)

        g1 = svd_mod.accumulate_channel_gram([torch.tensor(v_raw, dtype=torch.float32)])
        g2 = svd_mod.accumulate_channel_gram([torch.tensor(v_rot, dtype=torch.float32)])
        self.assertTrue(np.allclose(g1, g2, atol=1e-5))

        spec = svd_mod.gram_eigenspectrum(g1, top_k=4)
        self.assertGreater(spec["top_k_energy_fraction"], 0.9999)
        self.assertLessEqual(spec["effective_rank"], 4.05)
        self.assertGreater(svd_mod.retained_norm_fraction(g2, spec["basis"]), 0.9999)

    def test_adaptive_conformal_uq_and_lattice_rescaling(self) -> None:
        rng = np.random.default_rng(7)
        n_val, n_test = 300, 300
        sigma_val = rng.uniform(0.01, 0.06, size=n_val)
        sigma_test = rng.uniform(0.01, 0.06, size=n_test)
        val_y = rng.normal(0.5, 0.2, size=n_val)
        test_y = rng.normal(0.5, 0.2, size=n_test)

        val_preds = val_y[None, :] + rng.normal(0.0, 1.0, size=(5, n_val)) * sigma_val[None, :]
        test_preds = test_y[None, :] + rng.normal(0.0, 1.0, size=(5, n_test)) * sigma_test[None, :]

        cal = uq_mod.fit_adaptive_conformal(val_y, val_preds, alpha=0.10, epsilon=0.015)
        ev = uq_mod.evaluate_conformal_intervals(test_y, test_preds, cal)
        self.assertGreater(ev["adaptive_coverage"], 0.80)
        self.assertGreaterEqual(
            ev["tertiles"]["high_sigma"]["adaptive_coverage"],
            ev["tertiles"]["high_sigma"]["constant_coverage"],
        )

        # In-plane lattice rescaling must preserve c strictly
        lat = Lattice.hexagonal(3.00, 30.0)
        s = Structure(lat, ["C", "Ti"], [[0, 0, 0.5], [1 / 3, 2 / 3, 0.54]])
        s_scaled = lat_mod.rescale_inplane_lattice_a(s, 3.24)
        self.assertAlmostEqual(s_scaled.lattice.a, 3.24, places=6)
        self.assertAlmostEqual(s_scaled.lattice.c, 30.0, places=6)


if __name__ == "__main__":
    unittest.main()
