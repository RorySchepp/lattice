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
    # The same circuit at several factory counts stays on one side.
    tr, va = train.split([f"c{i}" for i in range(20)] * 4, 0.2, 0)
    assert not tr & va and len(va) == 4 and len(tr | va) == 20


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


def test_pack_top_packs_only_the_models_boards(tmp_path):
    pytest.importorskip("torch")
    import torch

    from lattice_weave.board_model import features, model
    from lattice_weave import core
    from lattice_weave.board_model.picker import ModelPicker, pack_top
    from lattice_weave.schedule_replay import check as replay
    from lattice_weave.volume_check import check_volume
    n = len(features.DIAGRAM_FEATURES) + len(features.BOARD_FEATURES)
    m = model.BoardScorer(n, hidden=8, layers=1)
    m.set_scaling(torch.randn(16, n))
    model.save(m, tmp_path / "m.pt", meta={"held_out": []})
    p = ModelPicker(tmp_path / "m.pt")
    r = pack_top(diagram(), p, 2, threads=2)
    keys = [{k: x[k] for k in ("cols", "rows", "c", "r")} for x in r["picker"]["proposed"]]
    assert keys == p.propose(diagram(), 2, 10)[:2]
    if not r["picker"]["fell_back"]:
        assert r["picker"]["packed"] == 2 * len(core.portfolio())
        assert len(r["summary"]["candidates"]) == 2
        vols = [c["volume"] for c in r["summary"]["candidates"] if c["volume"]]
        assert r["summary"]["volume"] == min(vols) == r["schedule"]["volume"]
    assert check_volume(r["schedule"]) == []
    assert replay(r["schedule"])[0] != "differs"


def test_picker_chooses_the_t_factory_count(tmp_path):
    pytest.importorskip("torch")
    import torch

    from lattice_weave.board_model import features, model
    from lattice_weave.board_model.picker import ModelPicker, pack_top, search_with
    from lattice_weave.volume_check import check_volume
    n = len(features.DIAGRAM_FEATURES) + len(features.BOARD_FEATURES)
    m = model.BoardScorer(n, hidden=8, layers=1)
    m.set_scaling(torch.randn(16, n))
    model.save(m, tmp_path / "m.pt", meta={"held_out": [], "t_factories_seen": [1, 2, 4], "factory_tiles": 15})
    p = ModelPicker(tmp_path / "m.pt", top_k=2)
    d = diagram()
    ranked = p.scores_over(d, [1, 2, 4], 10)
    assert {k["t_factories"] for _, k in ranked} == {1, 2, 4}
    t = p.choose_t(d, [1, 2, 4], 10)
    assert t == ranked[0][1]["t_factories"]
    r = search_with(d, p, t_choices=[1, 2, 4])
    assert r["picker"]["t_factories"] == t
    assert check_volume(r["schedule"]) == []
    top = pack_top(d, p, 3, t_choices=[1, 2, 4], threads=2)
    if not top["picker"]["fell_back"]:
        want = [k["t_factories"] for _, k in ranked[:3]]
        assert [x["t_factories"] for x in top["picker"]["proposed"]] == want
        assert check_volume(top["schedule"]) == []
    with pytest.warns(UserWarning, match="not \\[8\\]"):
        p.scores_over(d, [2, 8], 10)
    # The GUI passes the choices through.
    from lattice_weave import serve
    app = serve.App(FIXTURES)
    e = app.fixture({"name": "clifford-q4-s1"})
    board = {"kind": "model", "model": str(tmp_path / "m.pt"), "top_k": 2, "t_factories": 2,
             "period": 10, "t_choices": [1, 2, 4]}
    assert app.board({"diagram": e["id"], "board": board})["picker"]["t_factories"] == t


def test_failed_boards_are_learned_and_ranked_last(tmp_path):
    pytest.importorskip("torch")
    from lattice_weave.board_model import data, model, train
    from lattice_weave.board_model.picker import ModelPicker
    key = {"cols": "single", "rows": "single", "c": 4, "r": 4, "width": 8, "height": 8, "random": False}
    grid = [{**key, "volume": 100, "steps": 2, "error": None},
            {**key, "c": 2, "width": 4, "volume": None, "steps": None, "error": "no room"}]
    recs = [{"name": f"d{i}", "diagram": diagram(), "t_factories": 2, "period": 10, "grid": grid,
             "search": {"candidates": []}} for i in range(8)]
    assert [k["c"] for k, _ in train.examples(recs[0])] == [4]
    assert [k["c"] for k in train.failures(recs[0])] == [2]
    (tmp_path / "d.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    out = tmp_path / "m.pt"
    assert train.main([str(tmp_path / "d.jsonl"), "-o", str(out), "--epochs", "150", "--device", "cpu"]) == 0
    rep = model.checkpoint(out)["meta"]["report"]
    assert rep["first_choice_fails"] == 0 and rep["failed_boards_caught"] == 1
    assert model.ranking([1.0, 3.0, 2.0, 0.0], [0.9, 0.1, 0.2, 0.7]) == [2, 1, 3, 0]
    # A model without the failure output still loads, and expects no failures.
    old = model.BoardScorer(25, hidden=8, layers=1)
    old.config.pop("fail_head")
    model.save(old, tmp_path / "old.pt")
    p = ModelPicker(tmp_path / "old.pt")
    assert p.propose(diagram(), 2, 10) and model.predict_fail(p.model, [[0.0] * 25]) == [0.0]
    # The data step can add a model's own proposals to the grid.
    got = tmp_path / "p.jsonl"
    assert data.main(["-o", str(got), "--circuits", "1", "--qubits", "3-3", "--depth", "20-20", "--grid", "0",
                      "--random-boards", "0", "--workers", "1", "--propose", str(out), "--propose-k", "4"]) == 0
    assert any(g.get("proposed") for g in data.load(got)[0]["grid"])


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


def test_gui_picker_without_the_walk(tmp_path):
    pytest.importorskip("torch")
    import torch

    from lattice_weave import serve
    from lattice_weave.board_model import features, model
    from lattice_weave.volume_check import check_volume
    n = len(features.DIAGRAM_FEATURES) + len(features.BOARD_FEATURES)
    m = model.BoardScorer(n, hidden=8, layers=1)
    m.set_scaling(torch.randn(16, n))
    model.save(m, tmp_path / "m.pt", meta={"held_out": [], "t_factories_seen": [2, 4], "factory_tiles": 15})
    app = serve.App(FIXTURES, model=str(tmp_path / "m.pt"))
    d = app.fixture({"name": "fusion-q4-s1"})
    for t in (2, "auto"):
        board = {"kind": "model", "top_k": 2, "t_factories": t, "period": 10, "no_walk": True, "threads": 2}
        info = app.board({"diagram": d["id"], "board": board})
        assert info["problems"] == [] and info["search"]["candidates"]
        if not info["picker"]["fell_back"]:
            assert "the model's board" in info["label"]
        r = app.run({"diagram": d["id"], "board": board})
        assert check_volume(app.get_run(r["id"])["file"]) == []
