"""Локальная панель просмотра сигналов."""
from io import BytesIO

from matplotlib.figure import Figure
import numpy as np
import pandas as pd
import streamlit as st

from src.audio import RATE, analyze, read_audio
from src.evaluation import current
from src.journal import export, read_tags

st.set_page_config(page_title="ForestGuard", layout="wide")
st.markdown("""<style>
.stApp{background:#f6f7ef;color:#183d33}
h1,h2,h3{color:#124838!important}
[data-testid="stMetric"]{padding:1rem;background:#e1ecdf;border-radius:12px}
</style>""", unsafe_allow_html=True)
st.caption("ЛЕСНОЙ МОНИТОРИНГ    /    АКУСТИЧЕСКИЕ СОБЫТИЯ")
st.title("ForestGuard")
threshold, mode = current()
st.write(f"{mode} · **{threshold:.9g}** · Окно 5 с · Оценка AST от 0 до 1")
st.caption("Предупреждение требует прослушивания. Установить законность работ по звуку нельзя.")
left, right = st.columns([2, 1])
files = left.file_uploader("Записи WAV до 10 минут каждая", type="wav",
                           accept_multiple_files=True)
tags = right.file_uploader("Датчики · CSV (необязательно)", type="csv")
try:
    meta = read_tags(BytesIO(tags.getvalue()) if tags else None)
    if len({f.name for f in files}) != len(files):
        raise ValueError("У записей должны быть разные имена.")
except (ValueError, UnicodeError) as exc:
    st.error(str(exc))
    st.stop()

key = ([f.file_id for f in files], tags.file_id if tags else None, threshold)
if st.session_state.get("key") != key:
    st.session_state.update(key=key, journal=[])
if files:
    selected = st.selectbox("Прослушать", [f.name for f in files])
    raw = next(f.getvalue() for f in files if f.name == selected)
    try:
        x, _, length = read_audio(BytesIO(raw))
        st.audio(raw, format="audio/wav")
        stride = max(1, len(x)//5000)
        fig = Figure(figsize=(10, 2), layout="constrained")
        ax = fig.subplots()
        ax.plot(np.arange(0, len(x), stride)/RATE, x[::stride], color="#185B45", lw=.65)
        ax.set(xlabel="Время, с", ylabel="Амплитуда")
        st.pyplot(fig)
    except Exception as exc:
        st.error(f"Ошибка чтения WAV · {exc}")
if st.button("Проверить все записи", type="primary", disabled=not files):
    st.session_state.journal = []
    for file in files:
        with st.spinner(f"Анализ · {file.name}"):
            try:
                x = read_audio(BytesIO(file.getvalue()))[0]
                for row in analyze(x, threshold):
                    st.session_state.journal.append(
                        dict(filename=file.name, **meta.get(file.name, {}), **row)
                    )
            except Exception as exc:
                st.error(f"{file.name} · анализ не выполнен · {exc}")
if st.session_state.journal:
    df = pd.DataFrame(st.session_state.journal)
    alerts = df[df.alert]
    a, b, c = st.columns(3)
    a.metric("Проверено файлов", f"{df.filename.nunique()} из {len(files)}")
    b.metric("Окон с сигналом", len(alerts))
    c.metric("Максимум по пакету", f"{df.score.max():.6g}")
    if len(alerts):
        st.warning("Возможен звук работающей бензопилы. Проверьте отмеченные интервалы.")
        for name, count in alerts.groupby("filename").size().items():
            total = int((df.filename == name).sum())
            st.text(f"{name} · окон с сигналом {count} из {total}")
            st.progress(int(count) / total)
    else:
        st.success("В обработанных окнах целевой звук при этом пороге не обнаружен.")
    st.subheader("Журнал последней проверки")
    view = alerts if st.checkbox("Только предупреждения") else df
    table = view.rename(columns={
        "start_s": "Начало, с", "end_s": "Конец, с", "score": "Оценка",
        "threshold": "Порог", "alert": "Сигнал", "filename": "Файл",
        "site": "Участок", "sensor": "Датчик", "time": "Время записи"
    })
    html = table.to_html(index=False, escape=True, border=0, float_format="{:.7g}".format)
    st.markdown('<div style="overflow:auto;max-height:360px">' + html + '</div>',
                unsafe_allow_html=True)
    st.download_button("Скачать выборку CSV", export(view), "forestguard.csv", "text/csv")
