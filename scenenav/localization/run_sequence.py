"""Эксперимент: покадровый поиск против учёта последовательности (гейтинг, байесовский фильтр).

    python -m scenenav.localization.run_sequence --mosaic-dir data/mosaics/dubai_rgb_coloraug --out-dir results/seq

Постановки (db_src, query_src): ('gt','pred') — карта размечена заранее, кадр сегментируется на борту;
('pred','pred') — карта построена тем же сегментатором (оптимистично: запросы — окна той же предсказанной карты).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from scenenav.classes import NUM_CLASSES
from scenenav.localization.database import build_db, describe_crop
from scenenav.localization.metrics import error_stats
from scenenav.localization.retrieval import distances
from scenenav.localization.run_static import load_masks
from scenenav.localization.sequence import bayes_track, gated_track, motion_matrix, static_track
from scenenav.localization.sim import crop_at, make_trajectory

DEFAULT_SETTINGS = [("gt", "pred"), ("pred", "pred")]
DEFAULT_MODES = [("p_xy", "euclid"), ("grid", "l1"), ("p", "l1")]


def method_list(gate_radii=(250,), sigmas=(80,), betas=(4, 8, 16)):
    out = [("static", {})]
    out += [(f"gate_R{int(r)}", {"radius": r}) for r in gate_radii]
    out += [(f"bayes_s{int(s)}_b{b}", {"sigma": s, "beta": b}) for s in sigmas for b in betas]
    return out


def run(masks: dict, n_classes=NUM_CLASSES, window=256, stride=128, grid=3, n_traj=20, n_frames=30, step=40.0,
        seed=0, settings=DEFAULT_SETTINGS, modes=DEFAULT_MODES, methods=None, thresholds=(32, 64, 128), gsd=None):
    """-> (df по тайлам, errors {ключ: (n_траекторий_всего, T)}, examples {ключ: (истина, оценка) первой траектории тайла})."""
    methods = methods or method_list()
    rng = np.random.default_rng(seed)
    rows, errors, examples = [], {}, {}
    for tile, src in masks.items():
        dbs = {k: build_db(v, n_classes, window, stride, grid) for k, v in src.items()}
        trans_cache = {}
        per_key = {}
        for ti in range(n_traj):
            traj = make_trajectory(src["gt"].shape, window, n_frames, step, rng)
            q = {}
            for q_src in {s[1] for s in settings}:
                items = [crop_at(src[q_src], c, window) for c in traj]
                true = np.array([t for _, t in items])
                q[q_src] = [describe_crop(cr, n_classes, grid) for cr, _ in items]
            for db_src, q_src in settings:
                db = dbs[db_src]
                for mode, metric in modes:
                    D = np.stack([distances(x, db, mode, metric) for x in q[q_src]])
                    for name, p in methods:
                        if name == "static":
                            est = static_track(D, db.centers)
                        elif name.startswith("gate"):
                            est = gated_track(D, db.centers, p["radius"])
                        else:
                            key_t = (db_src, p["sigma"])
                            if key_t not in trans_cache:
                                trans_cache[key_t] = motion_matrix(db.centers, p["sigma"])
                            est, _ = bayes_track(D, db.centers, p["beta"], p["sigma"], trans=trans_cache[key_t])
                        err = np.linalg.norm(est - true, axis=1)
                        key = (db_src, q_src, mode, metric, name)
                        per_key.setdefault(key, []).append(err)
                        errors.setdefault(key, []).append(err)
                        if ti == 0:
                            examples[(tile,) + key] = (true, est)
        for key, lst in per_key.items():
            arr = np.array(lst)
            st = error_stats(arr.ravel(), thresholds, gsd)
            st["err_first5"] = float(arr[:, :5].mean())
            st["err_last10"] = float(arr[:, -10:].mean())
            rows.append({"tile": tile, "db_src": key[0], "query_src": key[1], "mode": key[2], "metric": key[3],
                         "method": key[4], **st})
    return pd.DataFrame(rows), {k: np.array(v) for k, v in errors.items()}, examples


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    keys = ["query_src", "db_src", "mode", "metric", "method"]
    cols = [c for c in df.columns if c.startswith(("mean_", "median_", "rmse_", "frac_", "err_"))]
    return df.groupby(keys, sort=False)[cols].mean().round(3).reset_index()


def pooled_summary(errors: dict, thresholds=(32, 64, 128), gsd=None) -> pd.DataFrame:
    """Статистика по ВСЕМ кадрам всех тайлов сразу (медиана/RMSE корректны, в отличие от среднего по тайлам)."""
    rows = []
    for key, arr in errors.items():
        st = error_stats(arr.ravel(), thresholds, gsd)
        st["err_first5"] = float(arr[:, :5].mean())
        st["err_last10"] = float(arr[:, -10:].mean())
        rows.append({"db_src": key[0], "query_src": key[1], "mode": key[2], "metric": key[3], "method": key[4], **st})
    return pd.DataFrame(rows)


def make_plots(df, errors, examples, mosaic_dir, out_dir, gsd=None):
    from scenenav.localization.plots import plot_by_frame, plot_cdf, plot_trajectory
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    unit, scale = ("м", gsd) if gsd else ("пиксели", 1.0)
    s = summarize(df)
    for (db_src, q_src, mode, metric), g in s.groupby(["db_src", "query_src", "mode", "metric"]):
        bayes = g[g.method.str.startswith("bayes")].sort_values("median_px")
        chosen = ["static"] + [m for m in g.method if m.startswith("gate")] + list(bayes.method.head(1))
        sel = {m: errors[(db_src, q_src, mode, metric, m)] for m in chosen}
        tag = f"{db_src}-{q_src}_{mode}_{metric}"
        plot_cdf(sel, out_dir / f"cdf_{tag}.png", f"CDF ошибки: база {db_src}, запрос {q_src}, {mode}/{metric}",
                 unit, scale)
        plot_by_frame(sel, out_dir / f"by_frame_{tag}.png",
                      f"Ошибка по номеру кадра: база {db_src}, запрос {q_src}, {mode}/{metric}", unit, scale)
    main_key = ("gt", "pred", "p_xy", "euclid")
    for tile in df.tile.unique():
        rgb_path = Path(mosaic_dir) / f"{tile}_rgb.png"
        if not rgb_path.exists():
            continue
        st = summarize(df[df.tile == tile])
        st = st[(st.db_src == main_key[0]) & (st.query_src == main_key[1]) & (st["mode"] == main_key[2])
                & st.method.str.startswith("bayes")].sort_values("median_px")
        pick = ["static"] + list(st.method.head(1))
        true = examples[(tile,) + main_key + ("static",)][0]
        est = {m: examples[(tile,) + main_key + (m,)][1] for m in pick}
        plot_trajectory(np.array(Image.open(rgb_path)), true, est, out_dir / f"trajectory_{tile}.png",
                        f"{tile}: траектория (база gt, запрос pred, p_xy)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mosaic-dir", required=True)
    ap.add_argument("--out-dir", default="results/seq")
    ap.add_argument("--tiles", nargs="*", default=None)
    ap.add_argument("--window", type=int, default=256)
    ap.add_argument("--stride", type=int, default=128)
    ap.add_argument("--n-traj", type=int, default=20)
    ap.add_argument("--n-frames", type=int, default=30)
    ap.add_argument("--step", type=float, default=40.0)
    ap.add_argument("--gate-radii", type=float, nargs="*", default=[250])
    ap.add_argument("--sigmas", type=float, nargs="*", default=[80])
    ap.add_argument("--betas", type=float, nargs="*", default=[4, 8, 16])
    ap.add_argument("--gsd", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df, errors, examples = run(load_masks(a.mosaic_dir, a.tiles), window=a.window, stride=a.stride,
                               n_traj=a.n_traj, n_frames=a.n_frames, step=a.step, seed=a.seed, gsd=a.gsd,
                               methods=method_list(a.gate_radii, a.sigmas, a.betas))
    df.to_csv(out / "sequence_results.csv", index=False)
    s = summarize(df)
    s.to_csv(out / "sequence_summary.csv", index=False)       # среднее по тайлам (каждый тайл с равным весом)
    pooled = pooled_summary(errors, gsd=a.gsd)
    pooled.to_csv(out / "sequence_pooled.csv", index=False)   # по всем кадрам сразу — основная таблица для диплома
    np.savez_compressed(out / "errors.npz", **{"|".join(map(str, k)): v for k, v in errors.items()})
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    print("ПУЛИРОВАННАЯ статистика (все кадры всех тайлов):")
    print(pooled.round(3).to_string(index=False))
    if not a.no_plots:
        make_plots(df, errors, examples, a.mosaic_dir, out, a.gsd)
        print("графики сохранены в", out)


if __name__ == "__main__":
    main()
