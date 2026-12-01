"""Склейка 9 частей тайла (сетка 3x3, порядок слева направо, сверху вниз) в одну карту.

Части одного тайла отличаются по размеру на 1 пиксель, поэтому каждая обрезается до минимального размера
в тайле (потеря не более 1 пикселя на шов). Порядок частей проверяется функцией check_layout.
"""
from pathlib import Path

import numpy as np
from PIL import Image


def tile_part_ids(manifest, tile: str) -> list:
    return sorted(manifest[manifest["tile"] == tile]["id"].tolist())


def load_part(root, sub: str, uid: str) -> np.ndarray:
    return np.array(Image.open(Path(root) / sub / f"{uid}.png"))


def stitch(parts, rows: int = 3, cols: int = 3) -> np.ndarray:
    if len(parts) != rows * cols:
        raise ValueError(f"Ожидалось {rows * cols} частей, получено {len(parts)}")
    h = min(p.shape[0] for p in parts)
    w = min(p.shape[1] for p in parts)
    out = np.zeros((rows * h, cols * w) + parts[0].shape[2:], dtype=parts[0].dtype)
    for i, p in enumerate(parts):
        r, c = divmod(i, cols)
        out[r * h:(r + 1) * h, c * w:(c + 1) * w] = p[:h, :w]
    return out


def check_layout(parts, rows: int = 3, cols: int = 3) -> dict:
    """Проверка порядка частей по непрерывности краёв.

    Для каждой части A (не в последнем столбце) среди всех остальных частей ищется та, у которой левый край
    лучше всего продолжает правый край A; доля случаев, когда это именно часть справа по принятому порядку,
    — h_acc. Аналогично для вертикали — v_acc. Значения около 1 подтверждают порядок; около 1/8 — случайность.
    """
    g = [np.asarray(p, dtype=np.float32).mean(axis=2) if p.ndim == 3 else np.asarray(p, dtype=np.float32)
         for p in parts]
    h = min(x.shape[0] for x in g)
    w = min(x.shape[1] for x in g)
    g = [x[:h, :w] for x in g]
    n = len(g)

    def acc(edge_a, edge_b, pairs):
        ok = 0
        for a, b in pairs:
            d = [np.abs(edge_a(g[a]) - edge_b(g[j])).mean() if j != a else np.inf for j in range(n)]
            ok += int(np.argmin(d) == b)
        return ok / max(len(pairs), 1)

    hp = [(r * cols + c, r * cols + c + 1) for r in range(rows) for c in range(cols - 1)]
    vp = [(r * cols + c, (r + 1) * cols + c) for r in range(rows - 1) for c in range(cols)]
    return {"h_acc": acc(lambda x: x[:, -1], lambda x: x[:, 0], hp),
            "v_acc": acc(lambda x: x[-1, :], lambda x: x[0, :], vp)}
