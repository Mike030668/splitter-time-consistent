"""Offline Synthetic & Recorded-Results CI Smoke Suite (0 GPU, 0 External Datasets, 0 K22 Weights)."""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "frozen_sources"))

from ofl_core import GeometryDiagnostics, ProgressTransitionDescriptor, RecursiveUpdater  # noqa: E402
import generate_stc_t059_diag_companion_f01b_v1 as f01b_gen  # noqa: E402
import stc_stage_a_t032_v3_ladder_core_v1 as t032  # noqa: E402


class _LinearStepOperator:
    def predict_delta(self, z_cur: np.ndarray, history: np.ndarray, desc: ProgressTransitionDescriptor) -> np.ndarray:
        return desc.dt * (0.1 * z_cur + 0.05)


class TestOfflineSyntheticSmoke(unittest.TestCase):
    def test_01_splitter_v3c_zero_step_and_repeatability(self) -> None:
        torch.manual_seed(42)
        model = t032.build_v3_ladder_model("v3c", d_model=64)
        model.eval()
        z0 = torch.randn(1, 1280)
        th = torch.randn(1, 77, 1280)
        tm = torch.ones(1, 77, dtype=torch.bool)
        with torch.no_grad():
            out_zero = model(
                anchor_latent=z0, current_latent=z0, history_latents=z0.unsqueeze(1),
                history_progress=torch.zeros(1, 1), history_valid_mask=torch.ones(1, 1, dtype=torch.bool),
                text_hidden_states=th, text_valid_mask=tm, transition=torch.zeros(1, 5), mode="local",
            )
            self.assertEqual(float(torch.max(torch.abs(out_zero["delta_local"])).item()), 0.0)
            tr = torch.tensor([[0.2, 0.2, 0.0, 0.2, 0.2]], dtype=torch.float32)
            o1 = model(anchor_latent=z0, current_latent=z0, history_latents=z0.unsqueeze(1), history_progress=torch.zeros(1, 1), history_valid_mask=torch.ones(1, 1, dtype=torch.bool), text_hidden_states=th, text_valid_mask=tm, transition=tr, mode="local")["delta_local"]
            o2 = model(anchor_latent=z0, current_latent=z0, history_latents=z0.unsqueeze(1), history_progress=torch.zeros(1, 1), history_valid_mask=torch.ones(1, 1, dtype=torch.bool), text_hidden_states=th, text_valid_mask=tm, transition=tr, mode="local")["delta_local"]
            self.assertEqual(float(torch.max(torch.abs(o1 - o2)).item()), 0.0)

    def test_02_ofl_core_scaffold_geometry(self) -> None:
        updater = RecursiveUpdater(history_cap=16, alpha=2.0)
        traj = updater.rollout(_LinearStepOperator(), np.ones(16), n_steps=30)
        self.assertEqual(traj.shape, (31, 16))
        rng = np.random.default_rng(123)
        diverse = rng.normal(0, 1, size=(5, 64))
        self.assertGreater(GeometryDiagnostics.gram_and_resultant(diverse)["effective_rank"], 4.0)
        collapsed = np.tile(np.eye(1, 64, 5), (5, 1)) + rng.normal(0, 1e-4, size=(5, 64))
        self.assertLess(GeometryDiagnostics.gram_and_resultant(collapsed)["effective_rank"], 1.05)

    def test_03_full_ast_local_script_dependency_closure(self) -> None:
        fdir = REPO_ROOT / "frozen_sources"
        present = {p.stem for p in fdir.glob("*.py")}
        self.assertGreaterEqual(len(present), 35)
        missing = []
        for p in sorted(fdir.glob("*.py")):
            tree = ast.parse(p.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                mods = [a.name for a in node.names] if isinstance(node, ast.Import) else ([node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
                for m in mods:
                    base = m.split(".")[0]
                    if base.startswith(("stc_", "analyze_stc_", "generate_stc_")) and base not in present:
                        missing.append((p.name, base))
        self.assertEqual(missing, [], f"Missing local transitive imports: {missing}")

    def test_04_d1_sanitized_mirror_syntax_and_equivalence_marker(self) -> None:
        d1_path = REPO_ROOT / "frozen_sources" / "stc_stage_a_t056_d1_operator_discrimination_v1.py"
        txt = d1_path.read_text(encoding="utf-8")
        tree = ast.parse(txt)
        fn_names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        self.assertIn("main", fn_names)
        self.assertIn("STC_REPORTS_ROOT", txt)
        patch_txt = (REPO_ROOT / "frozen_sources" / "MIRROR_DIFFS.patch").read_text(encoding="utf-8")
        self.assertIn("stc_stage_a_t056_d1_operator_discrimination_v1.py", patch_txt)

    def test_05_offline_figure_f01b_regeneration(self) -> None:
        conv_csv = REPO_ROOT / "evidence_summaries" / "t059_diag_cross_prompt_convergence.csv"
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            res = f01b_gen.render_f01b(conv_csv, out_dir)
            self.assertEqual(res["status"], "OK")
            self.assertEqual(res["rows"], 54)
            self.assertTrue((out_dir / "T059-DIAG-F01B.svg").is_file())
            self.assertTrue((out_dir / "T059-DIAG-F01B.png").is_file())
            # Exact CSV parity with committed source CSV
            self.assertEqual(
                (out_dir / "T059-DIAG-F01B_source.csv").read_text(encoding="utf-8"),
                (REPO_ROOT / "figures_rendered" / "T059-DIAG-F01B_source.csv").read_text(encoding="utf-8"),
            )

    def test_06_provenance_and_pa_claim_map_integrity(self) -> None:
        prov = json.loads((REPO_ROOT / "frozen_sources" / "SOURCE_PROVENANCE_SHA256.json").read_text())
        for item in prov["scripts"]:
            fp = REPO_ROOT / "frozen_sources" / item["filename"]
            self.assertTrue(fp.is_file())
            self.assertEqual(hashlib.sha256(fp.read_bytes()).hexdigest(), item["packaged_sha256"])
        with (REPO_ROOT / "CLAIM_TO_ARTIFACT_MAP.csv").open("r", encoding="utf-8") as cf:
            rows = list(csv.DictReader(cf))
        self.assertGreaterEqual(len(rows), 9)
        self.assertTrue(any("PA-C144" in r["pa_claim_id"] for r in rows))


if __name__ == "__main__":
    unittest.main()
