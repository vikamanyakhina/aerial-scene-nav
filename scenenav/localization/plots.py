"""Графики для главы с результатами (matplotlib подключается лениво)."""
import numpy as np


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_cdf(errors: dict, path, title="", unit="пиксели", scale=1.0, xmax=None):
    """errors: {подпись: массив ошибок}. Доля кадров с ошибкой не больше x."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for label, e in errors.items():
        e = np.sort(np.asarray(e).ravel() * scale)
        ax.plot(e, np.arange(1, len(e) + 1) / len(e), label=label)
    ax.set_xlabel(f"Ошибка локализации, {unit}")
    ax.set_ylabel("Доля кадров")
    ax.set_title(title)
    if xmax:
        ax.set_xlim(0, xmax)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_by_frame(curves: dict, path, title="", unit="пиксели", scale=1.0):
    """curves: {подпись: массив (n_траекторий, T)} -> средняя и медианная ошибка по номеру кадра."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for label, arr in curves.items():
        arr = np.asarray(arr) * scale
        line, = ax.plot(np.arange(arr.shape[1]), np.median(arr, axis=0), label=label)
    ax.set_xlabel("Номер кадра в последовательности")
    ax.set_ylabel(f"Медианная ошибка, {unit}")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_trajectory(rgb: np.ndarray, true: np.ndarray, estimates: dict, path, title="", max_side=1400):
    """Истинная и оценённые траектории поверх мозаики (мозаика уменьшается для рисунка)."""
    from PIL import Image
    plt = _plt()
    h, w = rgb.shape[:2]
    k = min(1.0, max_side / max(h, w))
    img = Image.fromarray(rgb).resize((max(int(w * k), 1), max(int(h * k), 1)))
    fig, ax = plt.subplots(figsize=(8, 8 * img.size[1] / img.size[0]))
    ax.imshow(img)
    ax.plot(true[:, 0] * k, true[:, 1] * k, "-", color="lime", lw=2.5, label="истина")
    for label, est in estimates.items():
        ax.plot(est[:, 0] * k, est[:, 1] * k, ".-", lw=1, ms=4, label=label)
    ax.set_title(title)
    ax.axis("off")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_robustness(df, kind: str, path, db_src="pred", mode="p_xy", metric="euclid", unit="пиксели", scale=1.0):
    """df — pooled-таблица run_robustness; три панели: mIoU кадра, медианная ошибка, доля кадров < 128 px."""
    plt = _plt()
    d = df[(df.kind.isin([kind, "none"])) & (df.db_src == db_src) & (df["mode"] == mode) & (df.metric == metric)]
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    base = d[d.kind == "none"]
    for method, g in d[d.kind == kind].groupby("method"):
        g = g.sort_values("level")
        b = base[base.method == method]
        lv = [0.0] + list(g.level)
        ax[1].plot(lv, list(b.median_px * scale) + list(g.median_px * scale), "o-", label=method)
        ax[2].plot(lv, list(b.frac_lt_128px) + list(g.frac_lt_128px), "o-", label=method)
    g = d[(d.kind == kind) & (d.method == d.method.iloc[0])].sort_values("level")
    b = base[base.method == d.method.iloc[0]]
    ax[0].plot([0.0] + list(g.level), list(b.seg_miou) + list(g.seg_miou), "o-", color="gray")
    ax[0].set_title("mIoU сегментации кадра")
    ax[1].set_title(f"Медианная ошибка, {unit}")
    ax[2].set_title("Доля кадров с ошибкой < 128 px")
    for a in ax:
        a.set_xlabel(f"уровень: {kind}")
        a.grid(alpha=0.3)
    ax[1].legend(fontsize=8)
    fig.suptitle(f"Устойчивость к возмущению «{kind}» (база {db_src}, {mode}/{metric})")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
