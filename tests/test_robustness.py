import tempfile
import unittest
from pathlib import Path

import numpy as np

from scenenav.localization.perturb import PERTURBATIONS, apply_perturbation
from scenenav.localization.run_robustness import run
from tests.test_localization import label_mosaic

PALETTE = np.array([(60, 16, 152), (132, 41, 246), (110, 193, 228), (254, 221, 58), (226, 169, 41)], dtype=np.float32)


def fake_segmenter(batch):
    """«Сегментатор» по ближайшему цвету палитры — заменяет нейросеть в тестах."""
    d = np.stack([np.sqrt(((batch.astype(np.float32) - c) ** 2).sum(axis=-1)) for c in PALETTE])
    return d.argmin(axis=0).astype(np.uint8)


def make_data(seed=0, h=700, w=900):
    gt = label_mosaic(h=h, w=w, sigma=14, seed=seed)
    rgb = PALETTE[gt].astype(np.uint8)
    return {"rgb": rgb, "gt": gt, "pred": fake_segmenter(rgb[None])[0]}


class TestPerturb(unittest.TestCase):
    def setUp(self):
        self.d = make_data()
        self.rng = np.random.default_rng(0)

    def test_shapes_bounds_and_alignment_with_gt(self):
        center = (450, 350)
        for kind in PERTURBATIONS:
            for level in PERTURBATIONS[kind]:
                rgb, gt, c = apply_perturbation(self.d["rgb"], self.d["gt"], center, 128, kind, level, self.rng)
                self.assertEqual(rgb.shape, (128, 128, 3), (kind, level))
                self.assertEqual(gt.shape, (128, 128), (kind, level))
                self.assertTrue(64 <= c[0] <= 900 - 64 and 64 <= c[1] <= 700 - 64)
        # геометрия: RGB-кадр и разметка преобразованы согласованно (без шума сегментатор восстанавливает разметку)
        for kind, level in (("scale", 0.7), ("scale", 1.4), ("rotate", 30), ("rotate", 90), ("rotate", 180)):
            rgb, gt, _ = apply_perturbation(self.d["rgb"], self.d["gt"], center, 128, kind, level, self.rng)
            acc = float((fake_segmenter(rgb[None])[0] == gt).mean())
            self.assertGreater(acc, 0.9, (kind, level, acc))

    def test_photometric_changes_pixels_but_not_gt(self):
        base, g0, _ = apply_perturbation(self.d["rgb"], self.d["gt"], (450, 350), 128, "none", 0, self.rng)
        for kind, level in (("brightness", 0.5), ("haze", 0.6), ("blur", 3.0), ("noise", 16)):
            rgb, g, _ = apply_perturbation(self.d["rgb"], self.d["gt"], (450, 350), 128, kind, level, self.rng)
            self.assertFalse(np.array_equal(rgb, base), kind)
            self.assertTrue(np.array_equal(g, g0), kind)
        with self.assertRaises(ValueError):
            apply_perturbation(self.d["rgb"], self.d["gt"], (450, 350), 128, "нет", 1, self.rng)


class TestRunRobustness(unittest.TestCase):
    def test_pipeline_and_degradation(self):
        df = run({"T": make_data(1)}, lambda t: fake_segmenter, {"noise": (90,), "rotate": (90,)},
                 window=128, stride=64, n_traj=3, n_frames=10, step=20.0, seed=0,
                 modes=[("p_xy", "euclid"), ("p", "l1")])
        self.assertEqual(set(df.kind), {"none", "noise", "rotate"})
        self.assertEqual(set(df.db_src), {"pred", "gt"})
        sel = df[(df.db_src == "pred") & (df["mode"] == "p_xy") & (df.method == "static")].set_index("kind")
        self.assertGreater(sel.loc["none", "seg_miou"], sel.loc["noise", "seg_miou"])   # шум ухудшает сегментацию
        self.assertGreater(sel.loc["none", "seg_miou"], 0.95)                           # без возмущений — почти идеально
        self.assertLess(sel.loc["none", "median_px"], 150)                              # поиск работает на чистых кадрах
        # поворот на 90°: p_xy (учитывает положение) разрушается, p (только доли) почти инвариантен
        def frac(kind, mode):
            r = df[(df.kind == kind) & (df["mode"] == mode) & (df.method == "static") & (df.db_src == "pred")]
            return float(r.frac_lt_128px.iloc[0])
        self.assertLess(frac("rotate", "p_xy"), 0.5 * frac("none", "p_xy"))
        self.assertGreater(frac("rotate", "p"), 0.7 * frac("none", "p"))

    def test_plot_is_written(self):
        from scenenav.localization.plots import plot_robustness
        df = run({"T": make_data(2)}, lambda t: fake_segmenter, {"noise": (30, 90)}, window=128, stride=64,
                 n_traj=2, n_frames=6, step=20.0, db_srcs=("pred",), modes=[("p_xy", "euclid")])
        with tempfile.TemporaryDirectory() as tmp:
            plot_robustness(df, "noise", Path(tmp) / "r.png")
            self.assertTrue((Path(tmp) / "r.png").exists())


if __name__ == "__main__":
    unittest.main()
