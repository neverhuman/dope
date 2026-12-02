import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from research.levels import v8_targetdist as td
from research.levels.tests.targetdist_golden import CASES, GOLDEN, case
from research.levels.v8_single_encoding import SingleEncV8


class TargetDistReferenceTest(unittest.TestCase):
    def test_reference_reproduces_the_rust_golden_rows(self):
        for (kind, n, p, seed), want in GOLDEN:
            x, y = case(kind, n, p, seed)
            got = td.targetdist_landmarks(x, y, 1 if kind == 3 else 0)
            np.testing.assert_allclose(got, np.asarray(want, dtype=np.float32), atol=1e-5, err_msg=f"kind {kind}")

    def test_target_statistics_are_affine_invariant(self):
        for kind, n, p, seed in CASES:
            if kind == 3:
                continue
            x, y = case(kind, n, p, seed)
            a = td.targetdist_landmarks(x, y, 0)
            b = td.targetdist_landmarks(x, 3.5 * y - 7.0, 0)
            np.testing.assert_allclose(a, b, atol=1e-4)

    def test_row_order_is_irrelevant_below_the_landmark_cap(self):
        rng = np.random.default_rng(0)
        for kind, n, p, seed in CASES:
            if n > td.LM_ROWS:
                continue
            x, y = case(kind, n, p, seed)
            perm = rng.permutation(n)
            task = 1 if kind == 3 else 0
            np.testing.assert_allclose(td.targetdist_landmarks(x, y, task),
                                       td.targetdist_landmarks(x[perm], y[perm], task), atol=1e-6)

    def test_shape_signals_point_the_right_way(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(2000, 3)).astype(np.float32)
        counts = rng.poisson(2.0, size=2000).astype(np.float64)
        s = td.target_stats(counts)
        self.assertEqual(s[1], 1.0)                      # lattice
        self.assertAlmostEqual(np.arctanh(s[2]) * 3, 0.0, delta=0.15)  # Poisson: var/mean ~ 1
        heavy = td.target_stats(rng.pareto(1.5, size=2000))
        light = td.target_stats(rng.normal(size=2000))
        self.assertGreater(heavy[5], light[5])           # Hill tail
        bimodal = np.concatenate([rng.normal(size=1000), rng.normal(6.0, size=1000)])
        self.assertEqual(td.target_stats(bimodal)[6] * 8, 2)
        exposure = np.concatenate([rng.uniform(0.01, 1.0, 1700), np.ones(300)])
        self.assertEqual(td.exposure_flag(np.c_[x[:, :1], exposure]), 1.0)
        self.assertEqual(td.exposure_flag(x), 0.0)

    def test_classification_fills_landmarks_only(self):
        x, y = case(3, 150, 3, 14)
        v = td.targetdist_landmarks(x, y, 1)
        self.assertTrue(np.all(v[:10] == 0.0))
        self.assertGreater(v[12], 0.0)


class EvidenceLayoutGateTest(unittest.TestCase):
    def _inputs(self):
        torch.manual_seed(0)
        col = torch.randn(1, 3, 128)
        edge = torch.randn(1, 3, 3, 16)
        glob = torch.randn(1, 160)
        bumped = glob.clone()
        bumped[:, 70:83] += 5.0
        return col, edge, glob, bumped

    def test_v1_weights_never_see_slots_70_to_82(self):
        torch.manual_seed(0)
        m = SingleEncV8(d_model=32, n_heads=4, n_enc_layers=1, n_dec_layers=1).eval()
        col, edge, glob, bumped = self._inputs()
        with torch.no_grad():
            torch.testing.assert_close(m.encode_evidence(col, edge, glob)[1], m.encode_evidence(col, edge, bumped)[1])

    def test_v2_weights_use_them_and_say_so_in_the_export(self):
        torch.manual_seed(0)
        m = SingleEncV8(d_model=32, n_heads=4, n_enc_layers=1, n_dec_layers=1, evidence_layout="v2").eval()
        col, edge, glob, bumped = self._inputs()
        with torch.no_grad():
            a, b = m.encode_evidence(col, edge, glob)[1], m.encode_evidence(col, edge, bumped)[1]
        self.assertGreater(float((a - b).abs().max()), 0.0)
        with tempfile.TemporaryDirectory() as d:
            for layout, model in (("v2", m), ("v1", SingleEncV8(d_model=32, n_heads=4, n_enc_layers=1, n_dec_layers=1))):
                path = model.export_v8_safetensors(Path(d) / f"{layout}.safetensors")
                raw = path.read_bytes()
                meta = json.loads(raw[8 : 8 + int.from_bytes(raw[:8], "little")])["__metadata__"]
                self.assertEqual(meta.get("dope_v8_evidence_layout"), "v2-targetdist" if layout == "v2" else None)
                self.assertEqual(meta["dope_dse8_decoder"], "active-rank-v1")

    def test_unknown_layouts_are_refused(self):
        with self.assertRaises(ValueError):
            SingleEncV8(d_model=32, n_heads=4, evidence_layout="v3")


if __name__ == "__main__":
    unittest.main()
