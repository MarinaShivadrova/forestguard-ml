"""Настройка только на folds 1–3. Тест не меняет порог."""
import json

import numpy as np
import pandas as pd
from sklearn import metrics as m

from .audio import REV
from .dataset import OUT


def metrics(y, score, threshold):
    """AP и AUC оценивают ранжирование, остальные метрики зависят от порога."""
    pred = np.asarray(score) >= threshold
    tn, fp, fn, tp = m.confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(Accuracy=m.accuracy_score(y, pred),
                Precision=m.precision_score(y, pred, zero_division=0),
                Recall=m.recall_score(y, pred, zero_division=0),
                F1=m.f1_score(y, pred, zero_division=0),
                F2=m.fbeta_score(y, pred, beta=2, zero_division=0),
                AP=m.average_precision_score(y, score),
                AUC=m.roc_auc_score(y, score), TP=tp, FP=fp, TN=tn, FN=fn)


def tune(dev):
    """Перебираем уникальные оценки. При равном F2 приоритет полноте."""
    if set(dev.fold) != {1, 2, 3} or not dev.score.between(0, 1).all():
        raise ValueError("Для настройки нужны корректные оценки групп 1–3.")
    p, r, t = m.precision_recall_curve(dev.y, dev.score)
    p, r = p[:-1], r[:-1]
    eps = 1e-15
    grid = pd.DataFrame(dict(threshold=t, Precision=p, Recall=r,
                             F1=2*p*r/np.maximum(p+r, eps),
                             F2=5*p*r/np.maximum(4*p+r, eps)))
    best = grid.sort_values(["F2", "Recall", "threshold"], ascending=False)
    return float(best.iloc[0].threshold), grid


def freeze(dev):
    threshold, grid = tune(dev)
    grid.to_csv(OUT / "grid.csv", index=False)
    config = dict(threshold=threshold, revision=REV, folds=[1, 2, 3],
                  rule="max F2, recall, threshold")
    (OUT / "threshold.json").write_text(json.dumps(config, indent=2))
    return threshold, grid


def current():
    path = OUT / "threshold.json"
    if not path.exists():
        return 0.5, "Демонстрационный порог до настройки"
    config = json.loads(path.read_text())
    if config["revision"] != REV or not 0 <= config["threshold"] <= 1:
        raise ValueError("Проверьте конфигурацию порога.")
    return config["threshold"], "Порог по F2 на группах 1–3"


def compare(test, threshold):
    if set(test.fold) != {4, 5} or not test.score.between(0, 1).all():
        raise ValueError("Нужны оценки групп 4–5.")
    return pd.DataFrame.from_dict({
        "Всегда нет": metrics(test.y, np.zeros(len(test)), 0.5),
        "AST 0.5": metrics(test.y, test.score, 0.5),
        "AST F2": metrics(test.y, test.score, threshold)
    }, orient="index")


def recall_interval(test, threshold):
    """Ресемплируем целые источники с возвращением, сохраняя их фрагменты."""
    pos = test[test.y == 1]
    counts = (pos.score >= threshold).groupby(pos.src_file).agg(["sum", "size"])
    rng = np.random.default_rng(42)
    idx = rng.integers(len(counts), size=(5000, len(counts)))
    draws = counts.to_numpy()[idx].sum(axis=1)
    return np.quantile(draws[:, 0] / draws[:, 1], [.025, .975])
