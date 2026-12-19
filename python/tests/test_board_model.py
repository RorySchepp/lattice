"""The board picker plumbing: features, the board space, the search's
seeds, the data set and its examples. The PyTorch parts are tested only
when PyTorch is installed (``pip install -e '.[ml]'``)."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "crates/lattice-weave/tests/fixtures/diagrams"
pytestmark = pytest.mark.skipif(importlib.util.find_spec("lattice_weave._core") is None,
                                reason="build the Rust core first: pip install -e .")


def diagram(name="clifford-q4-s1"):
    return json.loads((FIXTURES / f"{name}.json").read_text())


def test_diagram_features():
    from lattice_weave.board_model import features
    d = diagram()
    f = features.diagram_features(d)
    assert list(f) == features.DIAGRAM_FEATURES
    assert (f["spiders"], f["wires"], f["t_spiders"]) == (9, 14, 5)
    assert (f["inputs"], f["outputs"], f["clifford"]) == (4, 4, 1)
    # Every wire crosses at least one cut; none crosses more than all wires.
    assert 1 <= f["cut_max"] <= f["wires"]
    # A chain of the gflow dependencies is at least two spiders long here
    # (spider 0 corrects 2, 5 and 7), and T depth is within it.
    assert 2 <= f["flow_depth"] <= f["spiders"] and 0 < f["t_depth"] <= f["flow_depth"]


def test_board_space_is_valid_boards():
    from lattice_weave import core
    from lattice_weave.board_model import space
    d = diagram()
    cands = space.candidates(d, 2, 10)
    assert cands and len({(k["cols"], k["rows"], k["c"], k["r"]) for k in cands}) == len(cands)
    for k in cands[:: max(1, len(cands) // 10)]:
        b = core.board_family(cols=k["cols"], rows=k["rows"], c=k["c"], r=k["r"],
                              inputs=4, outputs=4, t_factories=2)
        assert core.board_check(b) == [] and (b["width"], b["height"]) == (k["width"], k["height"])
    near = space.around(d, {"c": 4, "r": 2}, 1, 2, 10)
    assert {(k["cols"], k["rows"]) for k in near} == {(c, r) for c in space.PATTERNS for r in space.PATTERNS}


def test_search_starts_from_a_pickers_boards():
    from lattice_weave import core
    from lattice_weave.board_model.picker import BuiltinPicker, search_with

    class Fixed:
        def propose(self, d, t, period):
            return [{"cols": "single", "rows": "single", "c": 5, "r": 5}]

    d = diagram()
    base = core.search(d, instructions=False)
    same = search_with(d, BuiltinPicker(), instructions=False)
    assert same["summary"]["volume"] == base["summary"]["volume"]
    r = search_with(d, Fixed(), instructions=False)
    first = r["summary"]["candidates"][0]
    assert (first["cols"], first["rows"], first["c"], first["r"]) == ("single", "single", 5, 5)
    assert all((c["cols"], c["rows"]) == ("single", "single") for c in r["summary"]["candidates"])
    with pytest.raises(ValueError, match="seeds"):
        core.search(d, instructions=False, seeds=[{"cols": "single", "rows": "single", "c": 2}])


def test_data_set_records_and_examples(tmp_path):
    from lattice_weave.board_model import data, train
    out = tmp_path / "d.jsonl"
    args = ["-o", str(out), "--circuits", "2", "--qubits", "2-3", "--depth", "10-20",
            "--grid", "1", "--workers", "1"]
    assert data.main(args) == 0
    assert data.main(args) == 0  # resumes: nothing new
    recs = data.load(out)
    assert len(recs) == len(out.read_text().splitlines()) == 2
    for r in recs:
        assert r["search"]["volume"] == min(c["volume"] for c in r["search"]["candidates"])
        ex = train.examples(r)
        keys = [(k["cols"], k["rows"], k["c"], k["r"]) for k, _ in ex]
        assert len(keys) == len(set(keys)) > 1
    tr, va = train.split([r["name"] for r in recs] + ["x", "y", "z"], 0.4, 0)
    assert not tr & va and len(va) == 2


def test_model_picker_round_trip(tmp_path):
    pytest.importorskip("torch")
    import torch

    from lattice_weave.board_model import features, model
    from lattice_weave.board_model.picker import ModelPicker, search_with
    n = len(features.DIAGRAM_FEATURES) + len(features.BOARD_FEATURES)
    m = model.BoardScorer(n, hidden=8, layers=1)
    m.set_scaling(torch.randn(16, n))
    model.save(m, tmp_path / "m.pt", meta={"held_out": []})
    p = ModelPicker(tmp_path / "m.pt", top_k=2)
    keys = p.propose(diagram(), 2, 10)
    assert len(keys) == 2 and set(keys[0]) == {"cols", "rows", "c", "r"}
    assert search_with(diagram(), p, instructions=False)["summary"]["volume"] > 0


def test_gui_board_from_a_picker(monkeypatch, tmp_path):
    from lattice_weave import serve

    class Fixed:
        def propose(self, d, t, period):
            return [{"cols": "single", "rows": "single", "c": 5, "r": 5}]

    app = serve.App(FIXTURES, model=str(tmp_path / "board.pt"))
    assert app.state({})["model"] == str(tmp_path / "board.pt")
    d = app.fixture({"name": "clifford-q4-s1"})
    board = {"kind": "model", "model": "", "top_k": 2, "t_factories": 2, "period": 10}
    # No file at the default path: a clear error, not a crash.
    with pytest.raises(serve.ApiError, match="no board model"):
        app.board({"diagram": d["id"], "board": board})
    monkeypatch.setattr(serve.App, "picker", lambda self, path, k: Fixed())
    r = app.board({"diagram": d["id"], "board": board})
    assert r["picker"]["proposed"] == Fixed().propose(None, 2, 10) and not r["picker"]["fell_back"]
    first = r["search"]["candidates"][0]
    assert (first["cols"], first["rows"], first["c"], first["r"]) == ("single", "single", 5, 5)
    run = app.run({"diagram": d["id"], "board": board, "order": "all"})
    assert run["volume"] == r["search"]["volume"]


def test_gui_model_needs_torch_message(tmp_path):
    from lattice_weave import serve
    if importlib.util.find_spec("torch") is not None:
        pytest.skip("PyTorch is installed: the missing-PyTorch message cannot show")
    (tmp_path / "m.pt").write_bytes(b"not a model")
    app = serve.App(FIXTURES)
    with pytest.raises(serve.ApiError, match="PyTorch"):
        app.picker(str(tmp_path / "m.pt"), 3)
