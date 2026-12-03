"""Запуск исследования устойчивости на склеенных тайлах моделью соответствующего фолда (тайл — в тесте фолда).

    python -m scenenav.robustness_cli --exp dubai_rgb_coloraug --mosaic-dir data/mosaics/dubai_rgb_coloraug
Нужны: runs/<exp>/fold*_seed1/best.pt и маски/RGB склеенных тайлов (результат predict_mosaics).
Только модели на RGB (без текстурного канала).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from scenenav.classes import NUM_CLASSES
from scenenav.data.dataset import normalize_stack
from scenenav.localization.perturb import PERTURBATIONS
from scenenav.localization.plots import plot_robustness
from scenenav.localization.run_robustness import run
from scenenav.models.factory import build_model
from scenenav.train import get_device


def load_segmenters(exp, seed, runs, device):
    """tile -> (model, window)."""
    out = {}
    for ck in sorted((Path(runs) / exp).glob(f"fold*_seed{seed}/best.pt")):
        ckpt = torch.load(ck, map_location=device)
        cfg = ckpt["config"]
        if cfg["data"]["features"] != ["rgb"]:
            raise ValueError("Исследование устойчивости поддерживает только RGB-модели")
        model = build_model(cfg, ckpt["in_channels"], NUM_CLASSES)
        model.load_state_dict(ckpt["model"])
        model.to(device).eval()
        for tile in cfg["data"]["test_tiles"]:
            out[tile] = model
    return out


def make_segment_fn(model, device, batch=64):
    @torch.no_grad()
    def fn(rgbs: np.ndarray) -> np.ndarray:
        res = []
        for i in range(0, len(rgbs), batch):
            x = torch.from_numpy(np.stack([normalize_stack(r.astype(np.float32) / 255.0) for r in rgbs[i:i + batch]]))
            res.append(model(x.to(device)).argmax(1).cpu().numpy().astype(np.uint8))
        return np.concatenate(res)
    return fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="dubai_rgb_coloraug")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--mosaic-dir", required=True)
    ap.add_argument("--out-dir", default="results/robust")
    ap.add_argument("--tiles", nargs="*", default=None)
    ap.add_argument("--n-traj", type=int, default=8)
    ap.add_argument("--n-frames", type=int, default=30)
    ap.add_argument("--kinds", nargs="*", default=None, help="подмножество возмущений")
    ap.add_argument("--gsd", type=float, default=None)
    a = ap.parse_args()

    device = get_device()
    models = load_segmenters(a.exp, a.seed, a.runs, device)
    mosaic = Path(a.mosaic_dir)
    tiles = a.tiles or sorted(p.name[:-len("_gt.png")] for p in mosaic.glob("*_gt.png"))
    missing = [t for t in tiles if t not in models]
    if missing:
        raise FileNotFoundError(f"Нет чекпоинта фолда для тайлов {missing}; есть {sorted(models)}. "
                                f"Проверьте runs/{a.exp}/fold*_seed{a.seed}/best.pt")
    data = {t: {k: np.array(Image.open(mosaic / f"{t}_{k}.png")) for k in ("rgb", "gt", "pred")} for t in tiles}
    perts = {k: v for k, v in PERTURBATIONS.items() if not a.kinds or k in a.kinds}
    df = run(data, lambda t: make_segment_fn(models[t], device), perts, n_traj=a.n_traj, n_frames=a.n_frames,
             gsd=a.gsd)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "robustness_pooled.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    for db_src in ("pred", "gt"):
        main_tab = df[(df.db_src == db_src) & (df["mode"] == "p_xy")]
        print(f"\nбаза {db_src}, p_xy: качество сегментации кадра и ошибка локализации по условиям")
        print(main_tab.pivot_table(index=["kind", "level"], columns="method",
                                   values=["median_px", "frac_lt_128px"]).round(2).to_string())
        print(main_tab.groupby(["kind", "level"])[["seg_miou", "seg_share_mae"]].first().round(3).to_string())
    for kind in perts:
        plot_robustness(df, kind, out / f"robust_{kind}.png", scale=a.gsd or 1.0, unit="м" if a.gsd else "пиксели")
    print("сохранено в", out)


if __name__ == "__main__":
    main()
