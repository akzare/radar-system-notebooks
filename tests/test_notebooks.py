from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks"
NOTEBOOK_NAMES = sorted(p.name for p in NOTEBOOKS.glob("*.ipynb"))


def test_every_tutorial_notebook_is_found():
    assert len(NOTEBOOK_NAMES) >= 12, NOTEBOOK_NAMES


@pytest.mark.parametrize("notebook_name", NOTEBOOK_NAMES)
def test_tutorial_notebook_runs_from_a_clean_kernel(notebook_name):
    notebook = nbformat.read(NOTEBOOKS / notebook_name, as_version=4)
    client = NotebookClient(notebook, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(NOTEBOOKS.parent)}})
    client.execute()
