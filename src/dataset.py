"""Проверки разметки, загрузка оригинального ESC-50 и кэш AST."""
import hashlib
import struct
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

import requests
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .audio import REV, WINDOW, predict, read_audio

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "results"
IMG = ROOT / "images"
URL = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/"


def metadata():
    d = pd.read_csv(DATA / "esc50.csv")
    if (d.shape != (2000, 7) or d.isna().any().any()
            or d.filename.duplicated().any()
            or not d.filename.str.fullmatch(r"[1-5]-\d+-[A-Z]-\d+\.wav").all()
            or d.groupby(["category", "target"]).ngroups != 50
            or set(d.target) != set(range(50))
            or set(d.fold) != set(range(1, 6))
            or d.category.nunique() != 50
            or not d.groupby(["fold", "category"]).size().eq(8).all()):
        raise ValueError("Структура ESC-50 изменилась.")
    d["y"] = d.category.eq("chainsaw").astype(int)
    a, b = d[d.fold <= 3], d[d.fold > 3]
    if set(a.src_file) & set(b.src_file) or d.y.sum() != 40:
        raise ValueError("Пересечение источников или ошибка меток.")
    return d


def save_clip(path, content):
    """Проверить WAV до атомарной замены временного файла."""
    if len(content) < 44 or int.from_bytes(content[4:8], "little") + 8 != len(content):
        raise ValueError("Неполный WAV")
    x, rate, seconds = read_audio(BytesIO(content))
    if rate != 44100 or len(x) != WINDOW or seconds != 5:
        raise ValueError("Неожиданный формат ESC-50")
    tmp = path.with_suffix(".wav.part")
    tmp.write_bytes(content)
    tmp.replace(path)


def recover(archive, folder, missing):
    """Прочитать только целые записи GitHub ZIP до места обрыва."""
    header = struct.Struct("<4s5H3I2H")
    with archive.open("rb") as stream:
        while len(raw := stream.read(header.size)) == header.size:
            sig, _, flags, method, _, _, crc, size, full, n, extra = header.unpack(raw)
            if sig != b"PK\x03\x04" or flags & 9 or size > 10000000:
                break
            key = stream.read(n).decode("utf8", errors="replace")
            stream.seek(extra, 1)
            content = stream.read(size)
            name = key.removeprefix("ESC-50-master/audio/")
            if name not in missing or len(content) != size or full > 1000000:
                continue
            try:
                if method == 8:
                    content = zlib.decompressobj(-15).decompress(content, full + 1)
                if len(content) == full and zlib.crc32(content) == crc:
                    save_clip(folder / name, content)
            except (ValueError, zlib.error):
                continue


def download(d):
    """Возобновить загрузку с проверенных файлов, повторяя сетевые запросы."""
    from tqdm import tqdm

    folder = DATA / "audio"
    folder.mkdir(exist_ok=True)
    missing = {n for n in d.filename if not (folder / n).is_file()}
    archive = DATA / "esc.zip"
    if missing and archive.exists():
        if zipfile.is_zipfile(archive):
            with zipfile.ZipFile(archive) as z:
                for name in missing:
                    save_clip(folder / name, z.read("ESC-50-master/audio/" + name))
        else:
            recover(archive, folder, missing)
    pending = sorted(n for n in missing if not (folder / n).is_file())
    if not pending:
        return
    local = threading.local()

    def fetch(name):
        if not hasattr(local, "client"):
            local.client = requests.Session()
        for attempt in range(5):
            try:
                with local.client.get(URL + name, timeout=(12, 45)) as response:
                    response.raise_for_status()
                    save_clip(folder / name, response.content)
                return
            except (requests.RequestException, ValueError) as exc:
                if attempt == 4:
                    raise RuntimeError(f"Ошибка загрузки {name}. Повторите запуск.") from exc
                time.sleep(2 ** attempt)

    with ThreadPoolExecutor(max_workers=3) as pool:
        for i in range(0, len(pending), 60):
            list(tqdm(pool.map(fetch, pending[i:i+60]), total=len(d),
                      initial=len(d)-len(pending)+i, desc="ESC-50"))


def clip(name):
    return read_audio(DATA / "audio" / name)[0]


def inspect(d):
    """Останавливаем эксперимент при повреждении или утечке сигнала."""
    records = []
    for name in d.filename:
        try:
            x, rate, seconds = read_audio(DATA / "audio" / name)
            if len(x) != WINDOW or seconds != 5:
                raise ValueError("Ожидалось 5 секунд")
            records.append((rate, seconds, hashlib.sha256(x.tobytes()).hexdigest()))
        except Exception as exc:
            raise ValueError(f"Ошибка WAV {name}: {exc}") from exc
    d = d.copy()
    d[["hz", "seconds", "digest"]] = pd.DataFrame(records, index=d.index)
    if d.groupby("digest").fold.apply(lambda s: (s <= 3).nunique()).max() > 1:
        raise ValueError("Совпадение аудио между частями.")
    d.to_csv(OUT / "inventory.csv", index=False)
    return d


def score_group(d, name, batch=2):
    """Возобновить вычисления с последнего сохранённого пакета."""
    from tqdm.auto import tqdm

    if batch < 1:
        raise ValueError("Размер пакета должен быть положительным.")
    cache = OUT / f"{name}.csv"
    keys = ["filename", "digest", "revision"]
    frame = d.assign(revision=REV).reset_index(drop=True)
    if cache.exists():
        prev = pd.read_csv(cache, float_precision="round_trip")
        frame = frame.merge(prev[keys + ["score"]], how="left", on=keys,
                            validate="1:1")
    else:
        frame["score"] = np.nan
    missing = frame.index[~frame.score.between(0, 1)]
    for i in tqdm(range(0, len(missing), batch), desc=name):
        ids = missing[i:i + batch]
        frame.loc[ids, "score"] = predict([clip(n) for n in frame.loc[ids, "filename"]])
        tmp = cache.with_suffix(".tmp")
        frame.to_csv(tmp, index=False)
        tmp.replace(cache)
    return frame
