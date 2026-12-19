"""The schedule as a TQEC block graph: the block graph holds exactly the
schedule's blocks (read back, and by TQEC itself when it is installed), and
TQEC's reading computes the diagram. TQEC tests are skipped without TQEC
(``pip install -e '.[tqec]'``).

Volumes are made with the Rust tool (`target/release/weave place`).
"""

import copy
import json
import subprocess
from pathlib import Path

import pytest

from lattice_weave.schedule import schedule_file
from lattice_weave.tqec_export import _compare, block_graph, blocks, check, passed, read_back

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "target/release/weave"
FIXTURES = ROOT / "crates/lattice-weave/tests/fixtures/diagrams"
pytestmark = pytest.mark.skipif(not TOOL.exists(), reason="build the Rust tool first: cargo build --release")

try:
    import tqec  # noqa: F401

    HAVE_TQEC = True
except ImportError:
    HAVE_TQEC = False
needs_tqec = pytest.mark.skipif(not HAVE_TQEC, reason="TQEC is not installed: pip install -e '.[tqec]'")


@pytest.fixture(scope="module")
def schedules(tmp_path_factory) -> dict[str, dict]:
    tmp = tmp_path_factory.mktemp("schedules")
    out = {}
    for d in sorted(FIXTURES.glob("*.json")):
        if d.stem.startswith("bench"):
            continue
        p = tmp / f"{d.stem}.vol.json"
        subprocess.run([str(TOOL), "place", str(d), "-o", str(p)], check=True, capture_output=True)
        out[d.stem] = schedule_file(json.loads(p.read_text()))
    return out


def test_every_schedule_carries_its_block_graph(schedules):
    for name, s in schedules.items():
        g = s["tqec"]
        assert g == block_graph(s), name
        assert _compare(blocks(s), read_back(g)) == [], name
        bl = blocks(s)
        assert len(g["cubes"]) == len(bl["cubes"]) + len(bl["ports"])
        # Every link of the schedule is a pipe, and only those.
        assert len(g["pipes"]) == len(bl["pipes"])


def test_letters_are_swapped_for_tqec(schedules):
    s = schedules["clifford-q2-s1"]
    kinds = {tuple(c): k for sp in s["spiders"] for c, k in zip(sp["cells"], sp["kinds"])}
    for c in s["tqec"]["cubes"]:
        if c["kind"] != "P":
            k = kinds[tuple(c["position"])]
            assert c["kind"] == k.translate(str.maketrans("XZ", "ZX"))


def test_read_back_notices_a_changed_block_or_pipe(schedules):
    s = schedules["clifford-q3-s1"]
    g = copy.deepcopy(s["tqec"])
    c = next(c for c in g["cubes"] if c["kind"] != "P")
    c["kind"] = c["kind"][::-1] if c["kind"][::-1] != c["kind"] else "ZXZ"
    assert _compare(blocks(s), read_back(g))
    g = copy.deepcopy(s["tqec"])
    p = next(p for p in g["pipes"] if not p["kind"].endswith("H"))
    p["kind"] += "H"
    assert _compare(blocks(s), read_back(g))
    g = copy.deepcopy(s["tqec"])
    del g["pipes"][0]
    assert _compare(blocks(s), read_back(g))


def test_hadamard_pipes_avoid_blocks_with_equal_x_and_y_letters(schedules):
    for name, s in schedules.items():
        cubes = {tuple(c["position"]): c["kind"] for c in s["tqec"]["cubes"]}
        for p in s["tqec"]["pipes"]:
            if p["kind"].endswith("H"):
                for end in (p["u"], p["v"]):
                    k = cubes[tuple(end)]
                    assert k == "P" or k[0] != k[1], (name, p)


@needs_tqec
def test_tqec_reads_back_the_schedule_and_its_logic(schedules):
    for name in ("clifford-q2-s1", "clifford-q3-s1", "fusion-q2-s1", "clifford-q4-s1", "fusion-q3-s2"):
        res = check(schedules[name], stim=False)
        assert res["read_back"] == [], name
        assert res["logic"] == [], name


@needs_tqec
def test_tqec_logic_notices_a_wrong_wire(schedules):
    s = copy.deepcopy(schedules["clifford-q3-s1"])
    # Make a Hadamard pipe plain on both sides (letters too): a valid block
    # graph that computes something else.
    d = s["diagram"]
    w = next(w for w in s["wires"] if w["hadamard"])
    d["wires"][w["wire"]]["hadamard"] = False
    res = check(s, stim=False)
    assert res["read_back"] or res["logic"]


@needs_tqec
def test_stim_on_a_small_schedule(schedules):
    res = check(schedules["clifford-q2-s1"], stim=True)
    assert passed(res), res


@needs_tqec
def test_tqec_logic_notices_a_wrong_colour(schedules):
    s = copy.deepcopy(schedules["clifford-q3-s1"])
    sp = next(x for x in s["diagram"]["spiders"] if x["colour"] == "X")
    sp["colour"] = "Z"
    res = check(s, stim=False)
    assert res["read_back"] == [] and res["logic"]


@needs_tqec
@pytest.mark.xfail(reason="TQEC (GitHub 6a88133) compiles this valid chain to a non-deterministic observable",
                   strict=False)
def test_known_tqec_issue():
    """Four blocks, shrunk from clifford-q3-s1's block graph: a Hadamard
    pipe along y, a pipe one step down, a pipe along x. TQEC accepts it
    (``validate``) and finds one correlation surface, but the compiled
    circuit's observable is not deterministic. Flipped in time it passes."""
    from tqec import BlockGraph, compile_block_graph
    from tqec.compile.convention import FIXED_BOUNDARY_CONVENTION
    from tqec.utils.position import Position3D as P

    g = BlockGraph("chain")
    for p, k in (((1, 5, 2), "ZXX"), ((1, 6, 2), "XZZ"), ((1, 6, 1), "XZX"), ((2, 6, 1), "ZZX")):
        g.add_cube(P(*p), k)
    for u, v, k in (((1, 5, 2), (1, 6, 2), "ZOXH"), ((1, 6, 1), (1, 6, 2), "XZO"), ((1, 6, 1), (2, 6, 1), "OZX")):
        g.add_pipe(P(*u), P(*v), k)
    g.validate()
    c = compile_block_graph(g, convention=FIXED_BOUNDARY_CONVENTION, observables="auto").generate_stim_circuit(1)
    det, ob = c.compile_detector_sampler().sample(64, separate_observables=True)
    assert not det.any() and not ob.any()
