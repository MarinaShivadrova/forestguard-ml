"""Графики для ноутбука и README."""
import matplotlib.pyplot as plt
import numpy as np
from sklearn import metrics as m

from .audio import RATE
from .dataset import IMG, clip

plt.switch_backend("Agg")
GREEN, SAGE, RED = "#105342", "#92BCA3", "#B44523"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "text.color": "#192F29", "figure.facecolor": "#FAFAF5"})


def save(fig, name):
    fig.savefig(IMG / (name + ".png"), dpi=160, bbox_inches="tight")
    plt.close(fig)


def overview(d):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), layout="constrained")
    for ax, series, title, labels in [
        (axes[0], d.groupby("y").size(), "Фрагменты ESC-50", ["Другие", "Бензопила"]),
        (axes[1], d[d.y == 1].groupby("fold").src_file.nunique(),
         "Источники бензопилы по группам", list("12345"))
    ]:
        bars = ax.bar(labels, series, color=GREEN, width=.6)
        ax.bar_label(bars, padding=3)
        ax.set(title=title, ylim=(0, max(series)*1.25), ylabel="Количество")
    save(fig, "overview")


def sounds(dev):
    import torchaudio
    import torch

    mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=RATE, n_fft=512, hop_length=160, n_mels=64
    )
    fig, axes = plt.subplots(3, 2, figsize=(10, 7), layout="constrained")
    for (a, b), kind in zip(axes, ["chainsaw", "engine", "hand_saw"]):
        name = dev.loc[dev.category == kind, "filename"].iloc[0]
        x = clip(name)
        power = mel(torch.from_numpy(x)).numpy()
        db = 10 * np.log10(np.maximum(power / max(power.max(), 1e-12), 1e-8))
        a.plot(np.arange(len(x))/RATE, x, lw=.4, color=GREEN)
        a.set(title=f"{kind} · {name}", ylabel="Амплитуда", xlabel="Время, с")
        im = b.imshow(db, origin="lower", extent=[0, 5, 0, 64], aspect="auto",
                      vmin=-80, vmax=0, cmap="viridis")
        b.set(xlabel="Время, с", ylabel="Мел-полоса")
    fig.colorbar(im, ax=axes[:, 1], label="дБ от пика записи")
    save(fig, "sounds")


def thresholds(grid, value):
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    for name, style in zip(["Precision", "Recall", "F1", "F2"], ["-", "--", ":", "-."]):
        ax.step(grid.threshold, grid[name], style, label=name, where="pre")
    ax.axvline(value, c=RED, label=f"Выбор {value:.5g}")
    ax.set(title="Настройка на группах 1–3", xlabel="Порог", ylabel="Метрика")
    ax.legend(loc="center left", bbox_to_anchor=(1, .5))
    save(fig, "thresholds")


def quality(test, threshold, table):
    fig, ((a, b), (c, e)) = plt.subplots(2, 2, figsize=(10, 8), layout="constrained")
    y, s = test.y, test.score
    m.ConfusionMatrixDisplay.from_predictions(
        y, s >= threshold, display_labels=["Другие", "Пила"], ax=a,
        cmap="Greens", colorbar=False
    )
    a.set(title="Матрица ошибок", xlabel="Решение", ylabel="Разметка")
    p, r, _ = m.precision_recall_curve(y, s)
    b.step(r, p, color=GREEN, where="post")
    b.axhline(y.mean(), ls=":", color=RED, label="Доля класса")
    b.set(title="Precision–Recall", xlabel="Полнота", ylabel="Точность тревог")
    b.legend()
    fpr, tpr, _ = m.roc_curve(y, s)
    c.plot(fpr, tpr, c=GREEN)
    c.plot([0, 1], [0, 1], ":", c=RED)
    c.set(title="ROC", xlabel="Доля ложных тревог среди прочих", ylabel="Полнота")
    for k, label, color, ls in [(0, "Другие", GREEN, "-"), (1, "Пила", RED, "--")]:
        values = s[y == k]
        e.hist(values, bins=np.linspace(0, 1, 26), weights=np.ones(len(values))/len(values),
               label=label, histtype="step", lw=2, color=color, ls=ls)
    e.axvline(threshold, c="black", ls=":", label="Порог")
    e.set(title="Оценки AST", xlabel="Оценка", ylabel="Доля внутри класса")
    e.legend()
    save(fig, "quality")
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    table[["Accuracy", "Precision", "Recall", "F1"]].T.plot.bar(
        ax=ax, rot=0, color=[SAGE, GREEN, RED], width=.8
    )
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.2f", fontsize=8)
    ax.set(title="Группы 4–5", ylim=(0, 1.18), ylabel="Метрика")
    ax.legend(loc="center left", bbox_to_anchor=(1, .5))
    save(fig, "comparison")
