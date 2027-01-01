"""Turn examples/shrink_a_decoder.py into a notebook, run it and keep its output, so that it can be read without running.

Usage: python scripts/notebook.py   (needs: pip install -e .[notebook])
"""
from __future__ import annotations

import re
from pathlib import Path

import nbformat
from nbclient import NotebookClient

FOLDER = Path(__file__).parents[1] / "examples"
NAME = "shrink_a_decoder"


def cells(script: str) -> list:
    """Each numbered comment becomes a text cell, the code after it a code cell."""
    intro, body = script.split('"""')[1], script.split('"""', 2)[2]
    head, *steps = re.split(r"^# (?=\d+\. )", body, flags=re.M)
    head = head.replace("import sys\n", "")
    text = intro.split("  python")[0].split("\n\n", 1)[1].split(" With --tune")[0].replace("next to this script", "in this folder")
    out = [nbformat.v4.new_markdown_cell(f"# A 3-bit image decoder on a photo it never saw\n\n{text.strip()}"),
           nbformat.v4.new_code_cell(head.strip().replace("Path(__file__).parent", "Path.cwd()")
                                      .replace("torch.manual_seed(0)", "torch.manual_seed(0);"))]
    for step in steps:
        rows = step.splitlines()
        text, code = rows[0].split(". ", 1)[1], "\n".join(rows[1:]).strip()
        if code.startswith('if "--tune" in sys.argv:'):
            continue  # the slow part stays in the script
        out += [nbformat.v4.new_markdown_cell(text), nbformat.v4.new_code_cell(code)]
    return out


def main() -> None:
    book = nbformat.v4.new_notebook(cells=cells((FOLDER / f"{NAME}.py").read_text(encoding="utf-8")))
    book.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    for number, cell in enumerate(book.cells):
        cell["id"] = f"cell-{number}"
    NotebookClient(book, timeout=600, resources={"metadata": {"path": str(FOLDER)}}).execute()
    for cell in book.cells:
        cell.metadata.pop("execution", None)
    nbformat.write(book, FOLDER / f"{NAME}.ipynb")
    print(f"wrote examples/{NAME}.ipynb")


if __name__ == "__main__":
    main()
