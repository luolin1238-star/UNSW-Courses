"""Execute the final notebook with the project's Python 3.13 kernel."""

import os
from pathlib import Path
import time

import nbformat
from nbclient import NotebookClient


root = Path(__file__).resolve().parents[1]
os.environ["PATH"] = str(root / ".venv" / "Scripts") + os.pathsep + os.environ["PATH"]
path = root / "student.ipynb"
notebook = nbformat.read(path, as_version=4)
client = NotebookClient(
    notebook,
    timeout=180,
    kernel_name="python3",
    resources={"metadata": {"path": str(root)}},
    allow_errors=False,
)
start = time.perf_counter()
client.execute()
nbformat.write(notebook, path)
print(f"Executed {sum(cell.cell_type == 'code' for cell in notebook.cells)} code cells")
print(f"Elapsed seconds: {time.perf_counter() - start:.3f}")
print(f"Notebook bytes: {path.stat().st_size}")
