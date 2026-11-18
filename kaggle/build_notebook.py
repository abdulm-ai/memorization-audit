"""Turn each kaggle/<name>.py (cells marked with "# %%") into kaggle/<name>.ipynb.

The .py is the source: it can be run and tested directly. The .ipynb is what
gets uploaded to Kaggle. A cell headed "# %% include: setup.py" is replaced by
that file's cells (when the .py runs directly, the cell's exec line does the
same), so every notebook shares one setup.

    python kaggle/build_notebook.py
"""

import json
import re
import sys
from pathlib import Path


def build(src: Path, dst: Path) -> None:
    cells, cur, kind = [], [], None

    def flush():
        if kind is None:
            return
        text = "\n".join(cur).strip("\n")
        if kind == "markdown":
            text = "\n".join(re.sub(r"^# ?", "", l) for l in text.splitlines())
        if text:
            cells.append({
                "cell_type": kind,
                "metadata": {},
                "source": [l + "\n" for l in text.splitlines()[:-1]] + [text.splitlines()[-1]],
                **({"outputs": [], "execution_count": None} if kind == "code" else {}),
            })

    lines = []
    for line in src.read_text(encoding="utf-8").splitlines():
        if line.startswith("# %% include:"):
            lines += (src.parent / line.split(":", 1)[1].strip()).read_text(encoding="utf-8").splitlines()
            lines.append("# %% (skip)")
        else:
            lines.append(line)
    skipping = False
    for line in lines:
        if line == "# %% (skip)":
            flush()
            kind, cur, skipping = None, [], True
            continue
        if skipping and not line.startswith("# %%"):
            continue  # the include cell's own exec line
        skipping = False
        if line.startswith("# %%"):
            flush()
            kind, cur = ("markdown" if "[markdown]" in line else "code"), []
            title = line[4:].replace("[markdown]", "").strip()
            if kind == "code" and title:
                cur.append(f"# {title}")
        else:
            cur.append(line)
    flush()
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    dst.write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8")
    print(f"{dst}: {len(cells)} cells")


if __name__ == "__main__":
    here = Path(__file__).parent
    for name in ("pilot", "attacks", "grid"):
        build(here / f"{name}.py", here / f"{name}.ipynb")
    sys.exit(0)
