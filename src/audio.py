"""Общий путь обработки WAV для исследования и интерфейса."""
import math
from functools import lru_cache

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"
REV = "f826b80d28226b62986cc218e5cec390b1096902"
RATE = 16000
WINDOW = 5 * RATE


def read_audio(file):
    """Декодировать PCM/float WAV, сохранить исходные параметры."""
    rate, x = wavfile.read(file)
    if not 4000 <= rate <= 192000 or not 0 < len(x) <= rate * 600:
        raise ValueError("Нужен непустой WAV до 10 минут, 4–192 кГц.")
    duration = len(x) / rate
    kind = x.dtype.kind
    scale = 2 ** (8 * x.itemsize - 1)
    x = x.astype("float32")
    if kind == "u":
        x = (x - scale) / scale
    elif kind == "i":
        x = x / float(scale)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if not np.isfinite(x).all() or abs(x).max() > 1.001:
        raise ValueError("Некорректные значения амплитуды.")
    g = math.gcd(rate, RATE)
    return resample_poly(x, RATE // g, rate // g).astype("float32"), rate, duration


def segments(x):
    """Сохранить реальную границу последнего отрезка до дополнения."""
    for start in range(0, len(x), WINDOW):
        part = x[start:start + WINDOW]
        yield start / RATE, (start + len(part)) / RATE, np.pad(
            part, (0, WINDOW - len(part))
        )


def target_id(labels):
    ids = [int(i) for i, name in labels.items()
           if name.strip().casefold() == "chainsaw"]
    if len(ids) != 1:
        raise ValueError("В конфигурации нужен ровно один класс Chainsaw.")
    return ids[0]


@lru_cache(maxsize=1)
def resources():
    """Загрузить один согласованный снимок модели и процессора."""
    import torch
    from transformers import ASTFeatureExtractor, ASTForAudioClassification

    processor = ASTFeatureExtractor.from_pretrained(MODEL, revision=REV)
    if processor.sampling_rate != RATE:
        raise ValueError("Неверная частота процессора.")
    model = ASTForAudioClassification.from_pretrained(
        MODEL, revision=REV, use_safetensors=True
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return processor, model.eval().to(device), target_id(model.config.id2label)


def predict(clips):
    """Независимый выход AudioSet для бензопилы, без выбора top-1."""
    import torch

    processor, model, idx = resources()
    with torch.inference_mode():
        features = processor(clips, sampling_rate=RATE, return_tensors="pt")
        logits = model(**features.to(model.device)).logits
        scores = logits[:, idx].sigmoid().cpu().numpy()
    if not np.isfinite(scores).all():
        raise ValueError("Модель вернула некорректные оценки.")
    return scores


def analyze(x, threshold, batch=2):
    """Вернуть журнал всех интервалов, включая отрицательные."""
    windows = list(segments(x))
    rows = []
    for pos in range(0, len(windows), batch):
        group = windows[pos:pos + batch]
        scores = predict([w[2] for w in group])
        for (start, end, _), score in zip(group, scores, strict=True):
            rows.append(dict(start_s=start, end_s=end, score=float(score),
                             threshold=threshold, alert=float(score) >= threshold))
    return rows
