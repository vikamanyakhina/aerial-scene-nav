"""Возмущения кадров запроса. Геометрические (масштаб, поворот) применяются к RGB-кадру и к эталонной разметке
одинаково, фотометрические (яркость, дымка, размытие, шум) — только к RGB.

Масштаб s: s>1 — «ниже летим» (кадр охватывает меньшую область), s<1 — «выше» (область больше).
"""
import cv2
import numpy as np

PERTURBATIONS = {
    "brightness": (0.5, 0.75, 1.3, 1.6),
    "haze": (0.2, 0.4, 0.6),
    "blur": (1.5, 3.0, 6.0),
    "noise": (8, 16, 32),
    "scale": (0.7, 0.85, 1.2, 1.4),
    "rotate": (10, 30, 90, 180),
}
HAZE_COLOR = np.array([205, 205, 210], dtype=np.float32)


def _extract(arr: np.ndarray, center, size: int):
    """Квадрат size x size вокруг center, сдвинутый внутрь карты при необходимости; -> (фрагмент, его центр)."""
    H, W = arr.shape[:2]
    if size > min(H, W):
        raise ValueError(f"Фрагмент {size}px больше карты {W}x{H}")
    x0 = int(np.clip(round(center[0] - size / 2), 0, W - size))
    y0 = int(np.clip(round(center[1] - size / 2), 0, H - size))
    return arr[y0:y0 + size, x0:x0 + size], np.array([x0 + size / 2, y0 + size / 2])


def apply_perturbation(rgb: np.ndarray, gt: np.ndarray, center, window: int, kind: str, level: float, rng):
    """-> (rgb_кадр (window,window,3) uint8, разметка кадра (window,window) uint8, истинный центр кадра)."""
    if kind == "scale":
        size = int(round(window / level))
        r, c = _extract(rgb, center, size)
        g, _ = _extract(gt, center, size)
        interp = cv2.INTER_AREA if size > window else cv2.INTER_LINEAR
        return (cv2.resize(r, (window, window), interpolation=interp),
                cv2.resize(g, (window, window), interpolation=cv2.INTER_NEAREST), c)
    if kind == "rotate":
        big = int(np.ceil(window * np.sqrt(2))) + 2
        r, c = _extract(rgb, center, big)
        g, _ = _extract(gt, center, big)
        M = cv2.getRotationMatrix2D((big / 2, big / 2), float(level), 1.0)
        r = cv2.warpAffine(r, M, (big, big), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        g = cv2.warpAffine(g, M, (big, big), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT)
        o = (big - window) // 2
        return r[o:o + window, o:o + window], g[o:o + window, o:o + window], c
    r, c = _extract(rgb, center, window)
    g, _ = _extract(gt, center, window)
    f = r.astype(np.float32)
    if kind == "none":
        pass
    elif kind == "brightness":
        f = f * float(level)
    elif kind == "haze":
        f = (1.0 - level) * f + level * HAZE_COLOR
    elif kind == "blur":
        f = cv2.GaussianBlur(f, (0, 0), float(level))
    elif kind == "noise":
        f = f + rng.normal(0.0, float(level), f.shape)
    else:
        raise ValueError(f"Неизвестное возмущение: {kind}")
    return np.clip(np.rint(f), 0, 255).astype(np.uint8), g, c
