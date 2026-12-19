"""The schedule as a TQEC block graph, and checks that TQEC holds exactly
the schedule and computes the circuit.

A schedule (``lattice-schedule``) is a block diagram: every cell is a cube
with boundary letters on its x, y and t faces, linked by plain or Hadamard
pipes. This module writes those blocks, unchanged, as a TQEC ``BlockGraph``
(its JSON form, ``BlockGraph.to_json`` / ``from_json``), so the work the
schedule describes is the work TQEC is given:

- every cell is a cube; its letters are swapped X <-> Z, because TQEC
  names a block's colour the other way round (a block with two Z letters
  is an X spider in Lattice Weave, a Z spider in TQEC);
- every link is a pipe: a spider's own links and its wires, Hadamard as the
  schedule has them;
- every input, output and injection is a port: ``in<q>`` one step below
  the input cell, ``out<q>`` one step above the output cell, and ``T<v>``,
  ``S<v>``, ``fix<v>`` (spider ``v``) on the T port or S source tile beside
  the injection cell. An injected state is in its spider's basis.

Checks (``check``):

- ``Read back``: the block graph, read back (by TQEC itself when it is
  installed: ``BlockGraph.from_dict``, ``validate``, ``to_dict``), has
  exactly the schedule's cubes, letters, pipes, Hadamard flags and ports;
- ``Logic`` (needs TQEC): TQEC's own ZX reading of the block graph has the
  same stabiliser flows on its ports as the schedule's diagram (each spider
  of its colour, injection legs open; unsigned);
- ``Stim`` (needs TQEC, small volumes): TQEC compiles the block graph to a
  surface-code circuit (``fixed_boundary`` convention, which has Hadamard
  pipes along x and y), fills its ports, and every detector and observable
  of the noiseless circuit is deterministic in Stim.

TQEC 0.2.0 (PyPI) compiles some Hadamard pipes wrongly; the Stim check
needs TQEC's GitHub code: ``pip install -e '.[tqec]'`` pins it.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Any

SWAP = str.maketrans("XZ", "ZX")
Pos = tuple[int, int, int]


def blocks(f: dict[str, Any]) -> dict[str, Any]:
    """The schedule's blocks: ``cubes`` {cell: letters}, ``pipes`` {(u, v):
    hadamard} with ``u < v``, ``ports`` {label: position}, ``port_of``
    {label: cell}. Raises ``ValueError`` if two ports would share a place."""
    b, d = f["board"], f["diagram"]
    width, steps = b["width"], f["steps"]
    orient = tuple(f.get("patches", "XZ"))
    cubes: dict[Pos, str] = {}
    for sp in f["spiders"]:
        for c, k in zip(sp["cells"], sp["kinds"]):
            cubes[tuple(c)] = k
    pipes: dict[tuple[Pos, Pos], bool] = {}

    def pipe(a, c, had: bool) -> None:
        a, c = tuple(a), tuple(c)
        pipes[(min(a, c), max(a, c))] = had

    for sp in f["spiders"]:
        for p, q in sp["pipes"]:
            pipe(p, q, False)
    for w in f["wires"]:
        pipe(w["a"], w["b"], bool(d["wires"][w["wire"]]["hadamard"]))

    def tile(p) -> tuple[int, int]:
        return (p % width, p // width) if isinstance(p, int) else (p[0], p[1])

    ports: dict[str, Pos] = {}
    port_of: dict[str, Pos] = {}

    def port(label: str, pos: Pos, cell: Pos, had: bool) -> None:
        if pos in cubes or pos in ports.values():
            raise ValueError(f"port {label} at {pos} clashes with another block or port")
        ports[label] = pos
        port_of[label] = cell
        pipe(pos, cell, had)

    for q in range(len(d["inputs"])):
        x, y = tile(b["inputs"][q])
        c = (x, y, 1)
        port(f"in{q}", (x, y, 0), c, (cubes[c][0], cubes[c][1]) != orient)
    for q in range(len(d["outputs"])):
        x, y = tile(b["outputs"][q])
        c = (x, y, steps)
        port(f"out{q}", (x, y, steps + 1), c, (cubes[c][0], cubes[c][1]) != orient)
    for e in f["injections"]:
        src = (b["t_ports"] if e["kind"] == "T" else b["s_sources"])[e["source"]]["pos"]
        x, y = tile(src)
        c = tuple(e["cell"])
        port(f"{e['kind']}{e['spider']}", (x, y, c[2]), c, False)
    return {"cubes": cubes, "pipes": pipes, "ports": ports, "port_of": port_of}


def _pipe_kind(u_kind: str, axis: int, had: bool) -> str:
    k = list(u_kind)
    k[axis] = "O"
    return "".join(k) + ("H" if had else "")


def block_graph(f: dict[str, Any], name: str | None = None) -> dict[str, Any]:
    """The schedule as a TQEC block graph, in TQEC's JSON form."""
    bl = blocks(f)
    cubes, pipes, ports = bl["cubes"], bl["pipes"], bl["ports"]
    if name is None:
        name = f["diagram"].get("source", {}).get("name") or "lattice-weave"
    tq = {c: k.translate(SWAP) for c, k in cubes.items()}
    out_cubes = [{"position": list(c), "kind": tq[c], "label": ""} for c in sorted(tq)]
    out_cubes += [{"position": list(p), "kind": "P", "label": label} for label, p in sorted(ports.items())]
    out_pipes = []
    for (u, v), had in sorted(pipes.items()):
        axis = next(i for i in range(3) if u[i] != v[i])
        if u in tq:
            walls = tq[u]
        else:
            # A port at u: its walls are the cube's, swapped across a Hadamard.
            walls = tq[v].translate(SWAP) if had else tq[v]
        out_pipes.append({"u": list(u), "v": list(v), "kind": _pipe_kind(walls, axis, had)})
    return {"name": name, "cubes": out_cubes, "pipes": out_pipes,
            "ports": {label: list(p) for label, p in sorted(ports.items())}}


def read_back(g: dict[str, Any]) -> dict[str, Any]:
    """Blocks from a TQEC block graph dict (cubes in Lattice Weave letters).
    Checks each pipe's walls against its cubes on the way."""
    cubes: dict[Pos, str] = {}
    ports: dict[str, Pos] = {}
    for c in g["cubes"]:
        p = tuple(c["position"])
        if str(c["kind"]).upper() in ("P", "PORT"):
            ports[c["label"]] = p
        else:
            cubes[p] = str(c["kind"]).translate(SWAP)
    pipes: dict[tuple[Pos, Pos], bool] = {}
    bad: list[str] = []
    for e in g["pipes"]:
        u, v = tuple(e["u"]), tuple(e["v"])
        u, v = min(u, v), max(u, v)
        kind = str(e["kind"])
        had = kind.endswith("H")
        pipes[(u, v)] = had
        axis = next(i for i in range(3) if u[i] != v[i])
        walls = kind[:3].translate(SWAP)
        for end, swapped in ((u, False), (v, had)):
            if end in cubes:
                want = walls.translate(SWAP) if swapped else walls
                ck = cubes[end]
                if any(want[i] != ck[i] for i in range(3) if i != axis):
                    bad.append(f"pipe {u}-{v} ({kind}) does not fit block {end} ({ck.translate(SWAP)})")
    return {"cubes": cubes, "pipes": pipes, "ports": ports, "bad": bad}


def _compare(want: dict[str, Any], got: dict[str, Any]) -> list[str]:
    out = list(got["bad"])
    for what in ("cubes", "pipes", "ports"):
        a, b = want[what], got[what]
        for key in sorted(set(a) | set(b), key=str):
            if a.get(key) != b.get(key):
                out.append(f"{what[:-1]} {key}: schedule {a.get(key)!r}, TQEC {b.get(key)!r}")
                if len(out) > 20:
                    return out
    return out


def tqec_version() -> str:
    """TQEC's version, and the commit when it came from GitHub (the PyPI
    0.2.0 and GitHub code both call themselves 0.2.0)."""
    import importlib.metadata as md

    try:
        dist = md.distribution("tqec")
    except md.PackageNotFoundError:
        return "?"
    v = dist.version
    try:
        url = json.loads(dist.read_text("direct_url.json") or "{}")
    except ValueError:
        url = {}
    commit = url.get("vcs_info", {}).get("commit_id")
    if commit:
        return f"{v} (GitHub {commit[:7]})"
    if url.get("url", "").startswith("file:"):
        return f"{v} (local source)"
    return v


def _tqec():
    try:
        import tqec  # noqa: F401
        from tqec import BlockGraph
    except ImportError:
        return None
    return BlockGraph


# --- Logic: stabiliser flows on the ports --------------------------------

def _expected(f: dict[str, Any], labels: list[str]):
    """The schedule's diagram as a PyZX graph with one boundary per port."""
    import pyzx as zx
    from pyzx.utils import EdgeType, VertexType

    d = f["diagram"]
    g = zx.Graph()
    sp = [g.add_vertex(VertexType.X if s.get("colour", "Z") == "X" else VertexType.Z) for s in d["spiders"]]
    for w in d["wires"]:
        g.add_edge((sp[w["a"]], sp[w["b"]]), EdgeType.HADAMARD if w["hadamard"] else EdgeType.SIMPLE)
    lab = {}

    def leg(label: str, v: int, had: bool) -> None:
        bnd = g.add_vertex(VertexType.BOUNDARY)
        g.add_edge((bnd, sp[v]), EdgeType.HADAMARD if had else EdgeType.SIMPLE)
        lab[label] = bnd

    for q, e in enumerate(d["inputs"]):
        leg(f"in{q}", e["spider"], e["hadamard"])
    for q, e in enumerate(d["outputs"]):
        leg(f"out{q}", e["spider"], e["hadamard"])
    reserved = f.get("fixes", "reserved") == "reserved"
    for s in d["spiders"]:
        k = s["k"] % 8
        if k % 2:
            leg(f"T{s['id']}", s["id"], False)
            if reserved:
                leg(f"fix{s['id']}", s["id"], False)
        elif k in (2, 6):
            leg(f"S{s['id']}", s["id"], False)
    return g, lab


def _flows(g, lab: dict[str, Any], order: list[str]) -> list[int]:
    """Unsigned stabiliser flows on the labelled legs, as GF(2) rows."""
    import pyzx as zx
    from pyzx.utils import EdgeType, VertexType

    g = g.copy()
    zx.simplify.to_gh(g)
    zx.simplify.spider_simp(g)
    zx.simplify.id_simp(g)
    zx.simplify.spider_simp(g)
    edges = list(g.edges())
    eid = {e: i for i, e in enumerate(edges)}

    def end(e, v):
        i = eid[e]
        xm, zm = 1 << (2 * i), 1 << (2 * i + 1)
        u, _ = g.edge_st(e)
        if v == u or g.edge_type(e) != EdgeType.HADAMARD:
            return xm, zm
        return zm, xm

    rows = []
    for v in g.vertices():
        t = g.type(v)
        if t == VertexType.BOUNDARY:
            continue
        ends = [end(e, v) for e in g.incident_edges(v)]
        a, b2 = (0, 1) if t == VertexType.Z else (1, 0)
        for p in ends[1:]:
            rows.append(ends[0][a] ^ p[a])
        s = 0
        for p in ends:
            s ^= p[b2]
        rows.append(s)
    piv: dict[int, int] = {}
    for r in rows:
        for pc, pr in piv.items():
            if r >> pc & 1:
                r ^= pr
        if r:
            c = r.bit_length() - 1
            for pc in list(piv):
                if piv[pc] >> c & 1:
                    piv[pc] ^= r
            piv[c] = r
    out = []
    for fcol in (c for c in range(2 * len(edges)) if c not in piv):
        vec = 1 << fcol
        for pc, pr in piv.items():
            if pr >> fcol & 1:
                vec |= 1 << pc
        ext = 0
        for j, label in enumerate(order):
            bv = lab[label]
            (e,) = list(g.incident_edges(bv))
            xm, zm = end(e, bv)
            if vec & xm:
                ext |= 1 << (2 * j)
            if vec & zm:
                ext |= 1 << (2 * j + 1)
        out.append(ext)
    return out


def _rank(rows: list[int]) -> int:
    piv: dict[int, int] = {}
    for r in rows:
        for pc, pr in sorted(piv.items(), reverse=True):
            if r >> pc & 1:
                r ^= pr
        if r:
            piv[r.bit_length() - 1] = r
    return len(piv)


def logic(f: dict[str, Any], g) -> list[str]:
    """Compare TQEC's ZX reading of block graph ``g`` with the diagram."""
    pz = g.to_zx_graph()
    lab = {label: pz.p2v[pos] for label, pos in g.ports.items()}
    eg, elab = _expected(f, list(lab))
    if set(lab) != set(elab):
        return [f"ports {sorted(set(lab) ^ set(elab))} are on one side only"]
    order = sorted(lab)
    a, b = _flows(pz.g, lab, order), _flows(eg, elab, order)
    ra, rb, rab = _rank(a), _rank(b), _rank(a + b)
    if ra == rb == rab == len(order):
        return []
    return [f"TQEC's reading has {ra} independent flows on {len(order)} ports, the diagram {rb}; together {rab}"]


# --- Stim ----------------------------------------------------------------

def stim_check(g, k: int = 1, shots: int = 64) -> tuple[list[str], str | None]:
    """Compile with TQEC (fixed_boundary convention), fill the ports, and
    sample the noiseless circuits: every detector and observable must be 0.
    Returns the findings and, if TQEC cannot build the circuit yet (a
    feature it has not implemented), why it was not run."""
    from tqec import compile_block_graph
    from tqec.compile.convention import FIXED_BOUNDARY_CONVENTION

    out = []
    try:
        filled = g.fill_ports_for_minimal_simulation() if g.num_ports else None
    except NotImplementedError as e:
        return [], f"TQEC cannot fill its ports yet ({str(e)[:120]})"
    runs = [(x.graph, x.observables) for x in filled] if filled else [(g, "auto")]
    for i, (gg, obs) in enumerate(runs):
        try:
            c = compile_block_graph(gg, convention=FIXED_BOUNDARY_CONVENTION, observables=obs).generate_stim_circuit(k)
        except NotImplementedError as e:
            # e.g. a port filled with a Y-basis state: TQEC has no Y cube yet.
            return out, f"TQEC cannot compile it yet: {str(e)[:120]}"
        except Exception as e:  # noqa: BLE001 - TQEC's own refusal is the finding
            if "Y" in str(e) and "non-timelike" in str(e):
                # TQEC filled a port beside a block with a Y-basis state,
                # which it can only join along t.
                return out, f"TQEC cannot compile it yet: {str(e)[:120]}"
            return [f"TQEC could not compile it: {type(e).__name__}: {str(e)[:200]}"], None
        det, ob = c.compile_detector_sampler().sample(shots, separate_observables=True)
        if det.any() or ob.any():
            out.append(f"filled graph {i}: {int(det.any(axis=0).sum())} detectors and "
                       f"{int(ob.any(axis=0).sum())} observables are not deterministic")
    return out, None


STIM_MAX_CUBES = 120


def check(f: dict[str, Any], stim: bool | None = None) -> dict[str, Any]:
    """All checks: ``{"tqec": version or None, "read_back": [...], "logic":
    [...] or None, "stim": [...] or None, "stim_skipped": reason or None}``.
    ``stim`` None: only for volumes of at most ``STIM_MAX_CUBES`` cubes."""
    res: dict[str, Any] = {"tqec": None, "read_back": [], "logic": None, "stim": None, "stim_skipped": None}
    try:
        want = blocks(f)
        d = block_graph(f)
    except (ValueError, KeyError) as e:
        res["read_back"] = [str(e)]
        return res
    BlockGraph = _tqec()
    if BlockGraph is None:
        res["read_back"] = _compare(want, read_back(d))
        res["stim_skipped"] = "TQEC is not installed"
        return res
    res["tqec"] = tqec_version()
    try:
        g = BlockGraph.from_dict(d)
        g.validate()
    except Exception as e:  # noqa: BLE001 - TQEC's own refusal is the finding
        res["read_back"] = [f"TQEC refused the block graph: {type(e).__name__}: {str(e)[:200]}"]
        return res
    res["read_back"] = _compare(want, read_back(g.to_dict()))
    res["logic"] = logic(f, g)
    if stim is None:
        stim = g.num_cubes <= STIM_MAX_CUBES
        if not stim:
            res["stim_skipped"] = f"{g.num_cubes} cubes (the Stim check runs up to {STIM_MAX_CUBES})"
    if stim:
        found, skipped = stim_check(g)
        if skipped and not found:
            res["stim_skipped"] = skipped
        else:
            res["stim"] = found
    return res


def passed(res: dict[str, Any]) -> bool:
    return not res["read_back"] and not res["logic"] and not res["stim"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="weave-tqec", description=__doc__.split("\n\n")[0])
    ap.add_argument("schedule", help="lattice-schedule (or lattice-volume) JSON file")
    ap.add_argument("-o", "--output", help="write the TQEC block graph (JSON) here")
    ap.add_argument("--check", action="store_true", help="read back, logic and (small volumes) Stim checks")
    ap.add_argument("--stim", choices=("auto", "always", "never"), default="auto")
    ap.add_argument("--json", action="store_true", help="print the check result as JSON")
    a = ap.parse_args(argv)
    with open(a.schedule) as fh:
        f = json.load(fh)
    try:
        g = block_graph(f)
    except ValueError as e:
        print(f"{a.schedule}: {e}", file=sys.stderr)
        return 1
    if a.output:
        with open(a.output, "w") as fh:
            json.dump(g, fh, indent=1)
    if not a.check:
        if not a.output:
            json.dump(g, sys.stdout, indent=1)
        return 0
    t0 = time.time()
    res = check(f, stim={"auto": None, "always": True, "never": False}[a.stim])
    res["seconds"] = round(time.time() - t0, 2)
    if a.json:
        print(json.dumps(res))
    else:
        print(f"TQEC {res['tqec'] or 'not installed'}")
        for what in ("read_back", "logic", "stim"):
            r = res[what]
            state = "skipped" if r is None else ("ok" if not r else f"{len(r)} findings")
            print(f"  {what.replace('_', ' ')}: {state}")
            for m in (r or [])[:10]:
                print(f"    {m}")
        if res["stim_skipped"]:
            print(f"  Stim skipped: {res['stim_skipped']}")
    return 0 if passed(res) else 1


if __name__ == "__main__":
    sys.exit(main())
