"""M5: the checker accepts every M4 output, catches every kind of broken
schedule, and its frame rules agree with the Rust frame tracker.

Schedules are made with the Rust tool (`target/release/lattice`); the tests
are skipped if it has not been built (`cargo build --release`).
"""

import json
import random
import subprocess
from pathlib import Path

import numpy as np
import pytest

from lattice import frontend
from lattice.checker import Checker, check, viz_page
from lattice.mutate import MUTATIONS, mutate

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "target/release/lattice"
FIXTURES = ROOT / "crates/lattice-core/tests/fixtures/diagrams"

pytestmark = pytest.mark.skipif(not TOOL.exists(), reason="build the Rust tool first: cargo build --release")


def run(*args) -> str:
    return subprocess.run([str(TOOL), *map(str, args)], check=True, capture_output=True, text=True).stdout


def rollout(diagram: Path, out: Path, *extra) -> dict | None:
    r = subprocess.run([str(TOOL), "rollout", str(diagram), "-o", str(out), *map(str, extra)], capture_output=True, text=True)
    if not out.exists():
        return None  # the diagram does not fit this board
    return json.loads(out.read_text())


@pytest.fixture(scope="module")
def schedules(tmp_path_factory) -> dict[str, dict]:
    """M4 outputs: every fixture on a roomy board (random steps, then the
    fallback), with external fixes, on a random board, and by the fallback alone."""
    tmp = tmp_path_factory.mktemp("schedules")
    out = {}
    for i, d in enumerate(sorted(FIXTURES.glob("*.json")), 1):
        name = d.stem
        variants = {
            "roomy": ["--seed", i],
            "ext": ["--seed", i, "--external-fixes", "--max-steps", 10],
            "fb": ["--seed", i, "--max-steps", 0],
        }
        for v, extra in variants.items():
            s = rollout(d, tmp / f"{name}-{v}.json", *extra)
            assert s is not None
            out[f"{name}-{v}"] = s
        for b in (i, i + 50, i + 90):
            s = rollout(d, tmp / f"{name}-rand.json", "--random-board", b, "--seed", i, "--max-steps", 15)
            if s is not None:
                out[f"{name}-rand"] = s
                break
    return out


def test_every_m4_output_passes(schedules):
    bad = {}
    for name, s in schedules.items():
        f = check(s, samples=6, seed=1)
        if f:
            bad[name] = f[:3]
    assert not bad
    assert len(schedules) >= 120


@pytest.mark.parametrize("level", ["fusion", "clifford"])
@pytest.mark.parametrize("q,depth,seed", [(3, 30, 11), (5, 40, 12), (8, 40, 13)])
def test_fresh_circuits_pass(tmp_path, level, q, depth, seed):
    """Front end -> environment -> checker, including the clifford level,
    whose frame rules only the sampling can confirm."""
    c = frontend.random_clifford_t(q, depth, seed)
    d = frontend.circuit_to_diagram(c, level, name=f"r{q}")
    p = tmp_path / "d.json"
    p.write_text(json.dumps(d))
    for k, extra in enumerate([[], ["--external-fixes"], ["--max-steps", 0], ["--max-steps", 8]]):
        s = rollout(p, tmp_path / f"s{k}.json", "--seed", seed + k, *extra)
        assert check(s, samples=6, seed=k) == []


def test_mutations_are_caught(schedules):
    """At least 15 kinds of broken schedule; every applicable case caught."""
    names = sorted(n for n in schedules if not n.startswith("bench"))
    applied = {m.name: 0 for m in MUTATIONS}
    missed = []
    for i, name in enumerate(names):
        for m in MUTATIONS:
            bad = mutate(schedules[name], m, seed=i)
            if bad is None:
                continue
            applied[m.name] += 1
            rules = {f["rule"] for f in check(bad, samples=8, seed=i)}
            if not rules & m.expect:
                missed.append((m.name, name, sorted(rules)))
    assert not missed
    assert sum(1 for n in applied.values() if n) >= 15, applied
    assert all(applied.values()), applied


def test_findings_have_locations(schedules):
    s = schedules["fusion-q4-s1-roomy"]
    for m in MUTATIONS:
        bad = mutate(s, m, 0)
        assert bad is not None, m.name
        f = check(bad, samples=8)
        assert f, m.name
        assert f[0]["at"].get("step") is not None or f[0]["rule"] in ("Board",), (m.name, f[0])


def test_rust_frame_agrees(schedules, tmp_path):
    """The Rust frame tracker (lattice frame) and the checker's own frame
    rules give the same fix decisions and corrections for the same outcomes."""
    rng = random.Random(5)
    for name in sorted(schedules)[::3]:
        s = schedules[name]
        sp = tmp_path / f"{name}.json"
        sp.write_text(json.dumps(s))
        for _ in range(3):
            neg = {"merge": [], "patch": [], "holder": [], "external_fix": []}

            def outcome(key):
                o = rng.random() < 0.5
                if o:
                    neg[key[0]].append(key[1])
                return o

            c = Checker(json.loads(json.dumps(s)))
            assert c.load()
            _, corr, fixes = c.frame(outcome)
            op = tmp_path / "outcomes.json"
            op.write_text(json.dumps(neg))
            rust = json.loads(run("frame", sp, "--outcomes", op, "--json"))
            assert [(f["spider"], f["step"], f["r"], f["applied"]) for f in rust["fixes"]] == [
                (f["spider"], f["step"], f["r"], f["applied"]) for f in fixes
            ], name
            assert {o["qubit"]: (o["x"], o["z"]) for o in rust["outputs"]} == {q: tuple(map(bool, v)) for q, v in corr.items()}, name


def test_sampling_needs_every_frame_rule(schedules, monkeypatch):
    """Breaking the frame rules is caught by the sampling."""
    import lattice.checker as C

    s = schedules["fusion-q4-s1-roomy"]
    orig = C.Checker.frame

    def no_corrections(self, outcome):
        ph, corr, fx = orig(self, outcome)
        return ph, {q: (False, False) for q in corr}, fx

    monkeypatch.setattr(C.Checker, "frame", no_corrections)
    assert {f["rule"] for f in check(s, samples=8)} == {"Sampling"}


def test_matrix_catches_a_wrong_phase(schedules):
    s = json.loads(json.dumps(schedules["fusion-q4-s1-roomy"]))
    # Change a Pauli phase (k 0 -> 4): no rule sees it, the matrix does.
    sp = next(x for x in s["diagram"]["spiders"] if x["k"] == 0)
    sp["k"] = 4
    assert {f["rule"] for f in check(s, samples=0)} == {"Matrix"}


def test_viz_page(schedules, tmp_path):
    s = schedules["clifford-q2-s0-roomy"]
    html = viz_page([("x", s, [])])
    assert '"format":"lattice-viz"' in html and "null</script>" not in html.split('id="lattice-data"')[1][:80]
