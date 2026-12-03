"""Покадровый поиск (без учёта последовательности): базовый эксперимент по эталонной базе.

Для каждой карты (тайла) строятся две базы — по эталонной разметке ('gt') и по предсказанию модели ('pred').
Запросы — окна вдоль случайных траекторий; их описание берётся тоже из 'gt' или из 'pred'.
Главная постановка: база по разметке, запрос по предсказанию сегментатора ('gt'->'pred' = db_src 'gt', query_src 'pred').

    python -m scenenav.localization.run_static --mosaic-dir data/mosaics/dubai_rgb --out static.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from scenenav.classes import NUM_CLASSES
from scenenav.localization.database import build_db, describe_crop
from scenenav.localization.metrics import error_stats
from scenenav.localization.retrieval import MODES, best_match
from scenenav.localization.sim import crop_at, make_trajectory


def run(masks: dict, n_classes=NUM_CLASSES, window=256, stride=128, grid=3, n_traj=20, n_frames=30,
        step=40.0, seed=0, thresholds=(32, 64, 128), gsd=None) -> pd.DataFrame:
    """masks: {tile: {'gt': ndarray, 'pred': ndarray}} -> таблица метрик по тайлам/режимам."""
    rng = np.random.default_rng(seed)
    rows = []
    for tile, src in masks.items():
        dbs = {k: build_db(v, n_classes, window, stride, grid) for k, v in src.items()}
        shape = src["gt"].shape
        trajs = [make_trajectory(shape, window, n_frames, step, rng) for _ in range(n_traj)]
        for q_src in ("gt", "pred"):
            queries = []
            for tr in trajs:
                for c in tr:
                    crop, true_c = crop_at(src[q_src], c, window)
                    queries.append((true_c, describe_crop(crop, n_classes, grid)))
            for db_src, db in dbs.items():
                for mode, metrics in MODES.items():
                    for metric in metrics:
                        err = [np.linalg.norm(best_match(q, db, mode, metric)[1] - tc) for tc, q in queries]
                        rows.append({"tile": tile, "db_src": db_src, "query_src": q_src, "mode": mode,
                                     "metric": metric, **error_stats(err, thresholds, gsd)})
            # нижняя граница качества: случайная ячейка базы
            for db_src, db in dbs.items():
                err = [np.linalg.norm(db.centers[rng.integers(len(db.centers))] - tc) for tc, _ in queries]
                rows.append({"tile": tile, "db_src": db_src, "query_src": q_src, "mode": "random",
                             "metric": "-", **error_stats(err, thresholds, gsd)})
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    keys = ["query_src", "db_src", "mode", "metric"]
    cols = [c for c in df.columns if c.startswith(("mean_", "median_", "rmse_", "frac_"))]
    return df.groupby(keys)[cols].mean().round(3).reset_index()


def load_masks(mosaic_dir, tiles=None) -> dict:
    """Читает <tile>_gt.png и <tile>_pred.png; при отсутствии файлов останавливается с понятным сообщением."""
    mosaic_dir = Path(mosaic_dir)
    if not mosaic_dir.is_dir():
        raise FileNotFoundError(
            f"Папка {mosaic_dir} не найдена. Если Colab перезапускался, локальный диск очищен: восстановите маски "
            f"с Диска или заново выполните python -m scenenav.predict_mosaics.")
    found = sorted(p.name[:-len("_gt.png")] for p in mosaic_dir.glob("*_gt.png"))
    names = list(tiles) if tiles else found
    if not names:
        raise FileNotFoundError(f"В {mosaic_dir} нет файлов *_gt.png (есть: {sorted(p.name for p in mosaic_dir.iterdir())[:10]})")
    out = {}
    for t in names:
        for kind in ("gt", "pred"):
            f = mosaic_dir / f"{t}_{kind}.png"
            if not f.exists():
                raise FileNotFoundError(f"Нет файла {f}")
        out[t] = {"gt": np.array(Image.open(mosaic_dir / f"{t}_gt.png")),
                  "pred": np.array(Image.open(mosaic_dir / f"{t}_pred.png"))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mosaic-dir", required=True)
    ap.add_argument("--tiles", nargs="*", default=None)
    ap.add_argument("--window", type=int, default=256)
    ap.add_argument("--stride", type=int, default=128)
    ap.add_argument("--n-traj", type=int, default=20)
    ap.add_argument("--n-frames", type=int, default=30)
    ap.add_argument("--step", type=float, default=40.0)
    ap.add_argument("--gsd", type=float, default=None, help="м/пиксель, если известен")
    ap.add_argument("--out", default="static_results.csv")
    a = ap.parse_args()
    df = run(load_masks(a.mosaic_dir, a.tiles), window=a.window, stride=a.stride, n_traj=a.n_traj,
             n_frames=a.n_frames, step=a.step, gsd=a.gsd)
    df.to_csv(a.out, index=False)
    pd.set_option("display.width", 250)
    print(summarize(df).to_string(index=False))


if __name__ == "__main__":
    main()
