"""Учёт последовательности кадров: три способа оценки позиции по матрице расстояний D (T кадров x N ячеек базы).

 * static — покадровый argmin (без истории);
 * gate   — жёсткое ограничение: кандидаты только в радиусе R от предыдущей оценки;
 * bayes  — гистограммный байесовский фильтр по ячейкам базы:
            b_t ∝ (T · b_{t-1}) * L_t, где T — гауссова модель движения (sigma_motion, пиксели),
            L_t = exp(-beta * z), z = (d - d_min) / (медиана(d) - d_min) — правдоподобие по расстоянию.
            Оценка — ячейка с максимумом апостериорной вероятности (MAP); небольшой равномерный «пол»
            позволяет восстановиться после потери трека.
"""
import numpy as np


def likelihood(d, beta: float) -> np.ndarray:
    d = np.asarray(d, dtype=np.float64)
    scale = np.median(d) - d.min()
    return np.exp(-beta * (d - d.min()) / (scale + 1e-9))


def motion_matrix(centers: np.ndarray, sigma: float) -> np.ndarray:
    """T[i,j] = P(ячейка i | предыдущая ячейка j); столбцы суммируются в 1."""
    diff = centers[:, None, :] - centers[None, :, :]
    k = np.exp(-(diff ** 2).sum(axis=2) / (2.0 * sigma ** 2))
    return k / k.sum(axis=0, keepdims=True)


def static_track(dist_seq: np.ndarray, centers: np.ndarray) -> np.ndarray:
    return centers[np.argmin(dist_seq, axis=1)]


def gated_track(dist_seq: np.ndarray, centers: np.ndarray, radius: float) -> np.ndarray:
    est, prev = [], None
    for d in dist_seq:
        if prev is None:
            j = int(np.argmin(d))
        else:
            inside = np.linalg.norm(centers - prev, axis=1) <= radius
            j = int(np.argmin(np.where(inside, d, np.inf))) if inside.any() else int(np.argmin(d))
        prev = centers[j]
        est.append(prev)
    return np.array(est)


def bayes_track(dist_seq: np.ndarray, centers: np.ndarray, beta: float = 8.0, sigma_motion: float = 80.0,
                floor: float = 1e-3, trans: np.ndarray = None):
    """-> (оценки центров (T,2), апостериорное распределение на последнем кадре)."""
    n = len(centers)
    trans = motion_matrix(centers, sigma_motion) if trans is None else trans
    belief, est = None, []
    for d in dist_seq:
        lik = likelihood(d, beta)
        belief = lik if belief is None else (trans @ belief) * lik
        belief = belief / belief.sum()
        belief = (1.0 - floor) * belief + floor / n
        est.append(centers[int(np.argmax(belief))])
    return np.array(est), belief
