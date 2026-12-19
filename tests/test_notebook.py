import json
from pathlib import Path

NB = Path(__file__).resolve().parents[1] / "notebooks" / "01_story.ipynb"


def _load() -> dict:
    return json.loads(NB.read_text(encoding="utf-8"))


def _code_cells(nb: dict) -> list[dict]:
    return [c for c in nb["cells"] if c["cell_type"] == "code"]


def test_notebook_has_outputs_and_no_errors():
    cells = _code_cells(_load())
    assert cells
    for cell in cells:
        assert cell["execution_count"] is not None
        assert all(o["output_type"] != "error" for o in cell["outputs"])


def test_notebook_does_not_fetch():
    text = NB.read_text(encoding="utf-8")
    assert "fetch_prices" not in text
    assert "yfinance" not in text


def test_notebook_finds_repo_root_from_either_cwd():
    first = "".join(_code_cells(_load())[0]["source"])
    assert "pyproject.toml" in first
    assert "Path.cwd().parent" in first


def test_notebook_has_no_execution_metadata():
    for cell in _load()["cells"]:
        assert "execution" not in cell.get("metadata", {})
