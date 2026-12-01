"""Симуляция пролёта: гладкая случайная траектория центров окон по карте."""
import numpy as np


def make_trajectory(shape, window: int, n_frames: int, step: float, rng, turn_sigma: float = 0.25) -> np.ndarray:
    """(T,2) центры кадров (x,y) в пикселях; окно целиком внутри карты; шаг step пикселей между кадрами."""
    H, W = shape[:2]
    half = window / 2.0
    if W < window or H < window:
        raise ValueError("Карта меньше окна")
    pos = np.array([rng.uniform(half, W - half), rng.uniform(half, H - half)])
    heading = rng.uniform(0, 2 * np.pi)
    out = []
    for _ in range(n_frames):
        out.append(pos.copy())
        heading += rng.normal(0, turn_sigma)
        nxt = pos + step * np.array([np.cos(heading), np.sin(heading)])
        if nxt[0] < half or nxt[0] > W - half:
            heading = np.pi - heading
        if nxt[1] < half or nxt[1] > H - half:
            heading = -heading
        pos = np.clip(pos + step * np.array([np.cos(heading), np.sin(heading)]), [half, half], [W - half, H - half])
    return np.array(out)


def crop_at(mask: np.ndarray, center, window: int):
    """Вырезает окно с центром около center; возвращает (crop, точный центр вырезанного окна)."""
    H, W = mask.shape[:2]
    x0 = int(np.clip(round(center[0] - window / 2), 0, W - window))
    y0 = int(np.clip(round(center[1] - window / 2), 0, H - window))
    return mask[y0:y0 + window, x0:x0 + window], np.array([x0 + window / 2, y0 + window / 2])
