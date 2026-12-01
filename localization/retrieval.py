"""Поиск ближайшей сцены в эталонной базе.

Режимы описания (mode):
  'p'     — только доли классов;
  'p_xy'  — доли + центроиды классов (если класс есть только в одной из двух сцен, штраф за «несравнимые»
            координаты равен ожидаемому квадрату разности для несвязанных положений, 1/6 на ось);
  'grid'  — доли классов в ячейках сетки 3x3 (учитывает расположение без центроидов).
Метрики (metric): 'euclid', 'cosine', 'l1' (для 'p_xy' только 'euclid').
"""
import numpy as np

from scenenav.localization.database import SceneDB

MODES = {"p": ("euclid", "cosine", "l1"), "grid": ("euclid", "cosine", "l1"), "p_xy": ("euclid",)}
_UNRELATED_SQ = 2.0 / 6.0   # ожидаемый квадрат расстояния между случайными позициями (обе оси)


def _dist(a, b, metric):
    if metric == "euclid":
        return np.sqrt(((b - a) ** 2).sum(axis=1))
    if metric == "l1":
        return np.abs(b - a).sum(axis=1)
    if metric == "cosine":
        num = (b * a).sum(axis=1)
        den = np.linalg.norm(b, axis=1) * np.linalg.norm(a) + 1e-12
        return 1.0 - num / den
    raise ValueError(metric)


def distances(q: dict, db: SceneDB, mode: str = "p", metric: str = "euclid", xy_lambda: float = 0.5) -> np.ndarray:
    if mode == "p":
        return _dist(q["p"][None], db.p, metric)
    if mode == "grid":
        return _dist(q["grid"][None], db.grid, metric)
    if mode == "p_xy":
        if metric != "euclid":
            raise ValueError("p_xy поддерживает только euclid")
        d2 = ((db.p - q["p"][None]) ** 2).sum(axis=1)
        both = db.present & q["present"][None]
        one = db.present ^ q["present"][None]
        dxy = ((db.xy - q["xy"][None]) ** 2).sum(axis=2)
        return np.sqrt(d2 + xy_lambda ** 2 * (dxy * both + one * _UNRELATED_SQ).sum(axis=1))
    raise ValueError(mode)


def best_match(q: dict, db: SceneDB, mode: str = "p", metric: str = "euclid", xy_lambda: float = 0.5):
    d = distances(q, db, mode, metric, xy_lambda)
    j = int(np.argmin(d))
    return j, db.centers[j], float(d[j])
