"""Исследование устойчивости: возмущённый кадр -> повторная сегментация -> описание -> поиск/фильтр.

База строится по ЧИСТОЙ карте (маска сегментатора 'pred' или разметка 'gt'), запросы — по возмущённым кадрам,
которые сегментатор обрабатывает заново. Для каждого условия считаются качество сегментации кадра
(mIoU, ошибка долей классов относительно разметки того же кадра) и ошибка локализации без фильтра и с фильтром.
"""
import numpy as np
import pandas as pd

from scenenav.classes import NUM_CLASSES
from scenenav.localization.database import build_db, describe_crop
from scenenav.localization.metrics import error_stats
from scenenav.localization.perturb import PERTURBATIONS, apply_perturbation
from scenenav.localization.retrieval import distances
from scenenav.localization.run_sequence import DEFAULT_MODES
from scenenav.localization.sequence import bayes_track, motion_matrix, static_track
from scenenav.localization.sim import make_trajectory
from scenenav.metrics import ConfusionMeter, share_mae

DEFAULT_METHODS = [("static", {}), ("bayes_s80_b8", {"sigma": 80, "beta": 8})]


def run(data: dict, segment_for, perturbations=PERTURBATIONS, n_classes=NUM_CLASSES, window=256, stride=128,
        grid=3, n_traj=8, n_frames=30, step=40.0, seed=0, db_srcs=("pred", "gt"), modes=DEFAULT_MODES,
        methods=DEFAULT_METHODS, thresholds=(32, 64, 128), gsd=None):
    """data: {tile: {'rgb','gt','pred'}}; segment_for(tile) -> f(пачка (B,H,W,3) uint8) -> (B,H,W) uint8.
    -> pooled DataFrame по условиям (с метриками сегментации кадров)."""
    conditions = [("none", 0.0)] + [(k, lv) for k, lvs in perturbations.items() for lv in lvs]
    errors, seg_cm, seg_mae = {}, {}, {}
    for tile, src in data.items():
        dbs = {s: build_db(src[s], n_classes, window, stride, grid) for s in db_srcs}
        trans = {s: {} for s in db_srcs}
        seg = segment_for(tile)
        trajs = [make_trajectory(src["gt"].shape, window, n_frames, step, np.random.default_rng([seed, ti]))
                 for ti in range(n_traj)]
        for ci, (kind, level) in enumerate(conditions):
            for ti, traj in enumerate(trajs):
                rng = np.random.default_rng([seed, ti, ci])
                items = [apply_perturbation(src["rgb"], src["gt"], c, window, kind, level, rng) for c in traj]
                rgbs = np.stack([i[0] for i in items])
                gts = [i[1] for i in items]
                true = np.array([i[2] for i in items])
                masks = seg(rgbs)
                cm = seg_cm.setdefault((kind, level), ConfusionMeter(n_classes))
                for m, g in zip(masks, gts):
                    cm.update(m, g)
                    seg_mae.setdefault((kind, level), []).append(share_mae(m, g, n_classes))
                q = [describe_crop(m, n_classes, grid) for m in masks]
                for db_src in db_srcs:
                    db = dbs[db_src]
                    for mode, metric in modes:
                        D = np.stack([distances(x, db, mode, metric) for x in q])
                        for name, p in methods:
                            if name == "static":
                                est = static_track(D, db.centers)
                            else:
                                if p["sigma"] not in trans[db_src]:
                                    trans[db_src][p["sigma"]] = motion_matrix(db.centers, p["sigma"])
                                est, _ = bayes_track(D, db.centers, p["beta"], p["sigma"], trans=trans[db_src][p["sigma"]])
                            errors.setdefault((db_src, kind, level, mode, metric, name), []).append(
                                np.linalg.norm(est - true, axis=1))
    rows = []
    for (db_src, kind, level, mode, metric, name), lst in errors.items():
        arr = np.array(lst)
        sm = seg_cm[(kind, level)].summary()
        rows.append({"db_src": db_src, "kind": kind, "level": level, "mode": mode, "metric": metric, "method": name,
                     **error_stats(arr.ravel(), thresholds, gsd),
                     "seg_miou": sm["miou"], "seg_pixel_acc": sm["pixel_acc"],
                     "seg_share_mae": float(np.mean(seg_mae[(kind, level)]))})
    return pd.DataFrame(rows)
