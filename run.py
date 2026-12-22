"""Исполнить ячейки в чистом процессе IPython и собрать отчёт."""
import argparse
import os
import zipfile
from pathlib import Path

import nbformat
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
from traitlets.config import Config

from src.dataset import ROOT


def execute(metadata_only=False):
    """Сохранить текст и HTML/PNG-выводы без локальных путей ядра."""
    path = Path("ForestGuard.ipynb")
    nb = nbformat.read(path, as_version=4)
    config = Config()
    config.HistoryManager.hist_file = ":memory:"
    shell = InteractiveShell.instance(config=config)
    count = 0
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        if metadata_only and count == 3:
            break
        count += 1
        print(f"Ячейка {count} · {cell.source.splitlines()[0][:64]}", flush=True)
        with capture_output(stderr=False) as captured:
            result = shell.run_cell(cell.source, store_history=False)
        result.raise_error()
        cell.execution_count = count
        cell.outputs = []
        if captured.stdout:
            print(captured.stdout, flush=True)
            cell.outputs.append(nbformat.v4.new_output(
                "stream", name="stdout", text=captured.stdout
            ))
        for item in captured.outputs:
            cell.outputs.append(nbformat.v4.new_output(
                "display_data", data=item.data, metadata=item.metadata
            ))
    nbformat.validate(nb)
    if not metadata_only or count == sum(
        c.cell_type == "code" and c.execution_count is not None for c in nb.cells
    ):
        nbformat.write(nb, path)
    if metadata_only:
        print("Проверка разметки завершена.")
        return
    with zipfile.ZipFile("ForestGuard-results.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for pattern in ["results/*.csv", "results/*.json", "images/*.png",
                        "ForestGuard.ipynb", "README.md"]:
            for item in ROOT.glob(pattern):
                z.write(item, item.relative_to(ROOT))
    print("Готово · ForestGuard-results.zip")


if __name__ == "__main__":
    os.chdir(ROOT)
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata-only", action="store_true")
    execute(parser.parse_args().metadata_only)
