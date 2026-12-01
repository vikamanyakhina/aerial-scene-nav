"""Эталонная база: окна карты скользящим шагом -> вектор сцены S каждого окна + координаты центра (в пикселях)."""
from dataclasses import dataclass

import numpy as np

from scenenav.classes import IGNORE_INDEX
from scenenav.scene.vector import scene_vector


@dataclass
class SceneDB:
    centers: np.ndarray   # (N,2) x,y центра окна в пикселях карты
    p: np.ndarray         # (N,K)
    xy: np.ndarray        # (N,K,2) центроиды классов в [0,1] внутри окна
    present: np.ndarray   # (N,K) bool
    grid: np.ndarray      # (N,g*g*K)
    window: int
    stride: int


def window_starts(length: int, window: int, stride: int) -> list:
    if length <= window:
        return [0]
    s = list(range(0, length - window + 1, stride))
    if s[-1] != length - window:
        s.append(length - window)
    return s


def describe_crop(crop: np.ndarray, n_classes: int, grid: int = 3, min_share: float = 0.005,
                  ignore: int = IGNORE_INDEX) -> dict:
    sv = scene_vector(crop, n_classes, ignore=ignore, min_share=min_share, grid=grid)
    return {"p": sv.p, "xy": sv.xy, "present": sv.present, "grid": sv.grid_p.reshape(-1)}


def build_db(mask: np.ndarray, n_classes: int, window: int = 256, stride: int = 128, grid: int = 3,
             min_share: float = 0.005) -> SceneDB:
    ys = window_starts(mask.shape[0], window, stride)
    xs = window_starts(mask.shape[1], window, stride)
    centers, items = [], []
    for y in ys:
        for x in xs:
            items.append(describe_crop(mask[y:y + window, x:x + window], n_classes, grid, min_share))
            centers.append((x + window / 2, y + window / 2))
    return SceneDB(np.array(centers, dtype=np.float64),
                   np.stack([i["p"] for i in items]), np.stack([i["xy"] for i in items]),
                   np.stack([i["present"] for i in items]), np.stack([i["grid"] for i in items]),
                   window, stride)
