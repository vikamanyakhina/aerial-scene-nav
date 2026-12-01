import unittest

import cv2
import numpy as np

from scenenav.localization.database import build_db, describe_crop
from scenenav.localization.metrics import error_stats
from scenenav.localization.mosaic import check_layout, stitch
from scenenav.localization.retrieval import MODES, best_match, distances
from scenenav.localization.run_static import run, summarize
from scenenav.localization.sim import crop_at, make_trajectory


def smooth_field(h, w, sigma, seed, channels=1):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(channels):
        f = cv2.GaussianBlur(rng.random((h, w)).astype(np.float32), (0, 0), sigma)
        out.append((f - f.min()) / (f.max() - f.min()))
    return np.stack(out, axis=2) if channels > 1 else out[0]


def label_mosaic(h=700, w=900, k=5, sigma=14, seed=0):
    return smooth_field(h, w, sigma, seed, channels=k).argmax(axis=2).astype(np.uint8)


class TestMosaic(unittest.TestCase):
    def _parts(self):
        img = (smooth_field(330, 330, 6, 1) * 255).astype(np.uint8)
        parts = []
        for r in range(3):
            for c in range(3):
                parts.append(img[r * 110: r * 110 + 110 + (r + c) % 2, c * 110: c * 110 + 110 + (r * c) % 2])
        return img, parts

    def test_stitch_shape_and_layout_check(self):
        img, parts = self._parts()
        m = stitch(parts)
        self.assertEqual(m.shape, (330, 330))                    # обрезка до минимального размера части
        ok = check_layout(parts)
        self.assertEqual((ok["h_acc"], ok["v_acc"]), (1.0, 1.0))
        shuffled = [parts[i] for i in (3, 7, 1, 8, 0, 5, 2, 6, 4)]
        bad = check_layout(shuffled)
        self.assertLess(bad["h_acc"] + bad["v_acc"], 1.5)        # неверный порядок обнаруживается


class TestRetrieval(unittest.TestCase):
    def setUp(self):
        self.mask = label_mosaic()
        self.db = build_db(self.mask, 5, window=128, stride=64)

    def test_exact_cell_is_found_in_all_modes(self):
        j0 = len(self.db.centers) // 2
        cx, cy = self.db.centers[j0]
        crop = self.mask[int(cy - 64): int(cy + 64), int(cx - 64): int(cx + 64)]
        q = describe_crop(crop, 5)
        for mode, metrics in MODES.items():
            for metric in metrics:
                d = distances(q, self.db, mode, metric)
                self.assertAlmostEqual(float(d[j0]), 0.0, places=6, msg=f"{mode}/{metric}")
                self.assertAlmostEqual(float(d.min()), 0.0, places=6)

    def test_static_run_beats_random(self):
        df = run({"T": {"gt": self.mask, "pred": self.mask}}, window=128, stride=64,
                 n_traj=4, n_frames=10, step=25.0, seed=1)
        s = summarize(df)
        g = s[(s.query_src == "gt") & (s.db_src == "gt") & (s["mode"] == "grid") & (s.metric == "euclid")]
        r = s[(s.query_src == "gt") & (s.db_src == "gt") & (s["mode"] == "random")]
        self.assertLess(float(g["median_px"].iloc[0]), 64.0)     # не хуже шага базы
        self.assertLess(float(g["mean_px"].iloc[0]), 0.5 * float(r["mean_px"].iloc[0]))
        for c in ("rmse_px", "frac_lt_32px", "frac_lt_64px", "frac_lt_128px"):
            self.assertIn(c, df.columns)


class TestSimAndMetrics(unittest.TestCase):
    def test_trajectory_inside_map(self):
        rng = np.random.default_rng(0)
        tr = make_trajectory((500, 800), 128, 200, 30.0, rng)
        self.assertEqual(tr.shape, (200, 2))
        self.assertTrue((tr[:, 0] >= 64).all() and (tr[:, 0] <= 800 - 64).all())
        self.assertTrue((tr[:, 1] >= 64).all() and (tr[:, 1] <= 500 - 64).all())
        crop, c = crop_at(np.zeros((500, 800), np.uint8), tr[10], 128)
        self.assertEqual(crop.shape, (128, 128))

    def test_error_stats(self):
        s = error_stats([0, 30, 60, 100], thresholds=(32, 64), gsd=0.5)
        self.assertAlmostEqual(s["mean_px"], 47.5)
        self.assertAlmostEqual(s["median_px"], 45.0)
        self.assertAlmostEqual(s["frac_lt_32px"], 0.5)
        self.assertAlmostEqual(s["mean_m"], 23.75)


if __name__ == "__main__":
    unittest.main()
