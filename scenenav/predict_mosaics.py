"""Предсказание масок на склеенных тайлах моделью соответствующего фолда (тайл в тесте этого фолда -> нет утечки).

    python -m scenenav.predict_mosaics --exp dubai_rgb --seed 1

Результат: <out>/<tile>_rgb.png, <tile>_gt.png, <tile>_pred.png
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from scenenav.classes import NUM_CLASSES
from scenenav.data.dataset import normalize_stack
from scenenav.infer import predict_mask
from scenenav.localization.mosaic import check_layout, load_part, stitch, tile_part_ids
from scenenav.models.factory import build_model
from scenenav.train import get_device


def main(exp="dubai_rgb", seed=1, runs="runs", out_root="data/mosaics", folds=(0, 1, 2, 3)):
    device = get_device()
    for fold in folds:
        ck = Path(runs) / exp / f"fold{fold}_seed{seed}" / "best.pt"
        if not ck.exists():
            print("нет чекпоинта", ck)
            continue
        ckpt = torch.load(ck, map_location=device)
        cfg = ckpt["config"]
        root = Path(cfg["data"]["processed_dir"])
        manifest = pd.read_csv(root / "manifest.csv")
        model = build_model(cfg, ckpt["in_channels"], NUM_CLASSES)
        model.load_state_dict(ckpt["model"])
        model.to(device).eval()
        out = Path(out_root) / exp
        out.mkdir(parents=True, exist_ok=True)
        for tile in cfg["data"]["test_tiles"]:
            ids = tile_part_ids(manifest, tile)
            rgb_parts = [load_part(root, "images", i) for i in ids]
            print(tile, "проверка порядка частей:", check_layout(rgb_parts))
            rgb = stitch(rgb_parts)
            stack = [rgb.astype(np.float32) / 255.0]
            for f in cfg["data"]["features"][1:]:
                stack.append(stitch([load_part(root, f"features/{f}", i) for i in ids])[..., None].astype(np.float32) / 255.0)
            x = torch.from_numpy(normalize_stack(np.concatenate(stack, axis=2)))
            pred = predict_mask(model, x, cfg["data"]["window"], device)
            Image.fromarray(rgb).save(out / f"{tile}_rgb.png")
            Image.fromarray(stitch([load_part(root, "masks", i) for i in ids])).save(out / f"{tile}_gt.png")
            Image.fromarray(pred).save(out / f"{tile}_pred.png")
            print(tile, "готово", rgb.shape[:2])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="dubai_rgb")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="data/mosaics")
    a = ap.parse_args()
    main(a.exp, a.seed, a.runs, a.out)
