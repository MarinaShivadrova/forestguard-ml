"""Сопоставление по имени файла и безопасный экспорт журнала."""
import pandas as pd


def read_tags(file):
    if file is None:
        return {}
    d = pd.read_csv(file, dtype=str, keep_default_na=False)
    cols = ["filename", "sensor", "time", "site"]
    if not set(cols) <= set(d) or d.filename.duplicated().any():
        raise ValueError("Нужны уникальные filename и поля sensor, time, site.")
    return d[cols].set_index("filename").to_dict("index")


def export(d):
    def safe(value):
        return "'" + value if value.lstrip().startswith(("=", "+", "-", "@")) else value

    clean = d.copy()
    for col in ["filename", "sensor", "time", "site"]:
        if col in clean:
            clean[col] = clean[col].astype(str).map(safe)
    return clean.to_csv(index=False).encode("utf-8-sig")
