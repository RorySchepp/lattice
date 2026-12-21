"""The route proof, checked by the schedule checker (no code shared with the
router): each case becomes a whole schedule, a column on every slot and one
connection made in empty layers."""

import itertools

import pytest

pytest.importorskip("lattice_weave._core")

from lattice_weave import core
from lattice_weave.volume_check import check_volume

PERP = {0: (1, 2), 1: (0, 2), 2: (0, 1)}


def kinds(cells, links, pinned):
    """Block types from the pinned links ``(cell, frame)`` of t links, spread
    over ``links`` ``(p, q, hadamard)``; ``q`` may be a tile giving a state."""
    faces = {c: {} for c in cells}
    for p, q, h in links:
        for a, b in ((p, q), (q, p)):
            if a in faces:
                axis = next(i for i in range(3) if a[i] != b[i])
                faces[a][(axis, b[axis] - a[axis])] = (b, h)
    out, todo = {}, [(c, 2, PERP[2][f]) for c, f in pinned]
    while todo:
        c, axis, chi = todo.pop()  # the X boundary across `axis` is normal to chi
        if c in out:
            continue
        axes = {a for a, _ in faces[c]} | {axis}
        p, q = PERP[axis]
        k = [None] * 3
        k[p], k[q] = ("X", "Z") if chi == p else ("Z", "X")
        if len(axes) == 1:
            k[axis] = "Z"
        else:
            odd = 3 - sum(axes)
            k[axis] = k[p if q == odd else q]
        out[c] = "".join(k)
        for (a, _), (o, h) in faces[c].items():
            if o in faces and o not in out:
                r, s = PERP[a]
                x = r if (k[r] == "X") != h else s
                todo.append((o, a, x))
    return out


def schedule(b, frames, u, goal, need):
    """The schedule of one case; ``frames``: each slot's column's frame."""
    slots = [(x, y) for y, r in enumerate(b["tiles"]) for x, c in enumerate(r) if c == "S"]
    kind = goal["kind"]
    n, iu = len(slots), slots.index(u)
    # Step 1 pins the frames, the T factories fill, then the empty layers;
    # a T's S fix gets layers of its own.
    pre = 2
    steps = pre + need * (2 if kind == "t" else 1) + 1
    cells = [{(x, y, t) for t in range(1, steps + 1)} for x, y in slots]
    outs, flags, wires, inject, k = list(slots), list(frames), [], [], [0] * n

    def go(g, base):
        r = core.fresh_route(b, u, frames[iu], g, need)
        assert r is not None
        path = [(x, y, base + l) for x, y, l in r["cells"]]
        at = (*r["meets"], base + r["layer"])
        return path, at

    links = []
    path, at = go(goal, pre + 1)
    if kind == "turn":
        cells[iu] = {(*u, t) for t in range(1, pre + 1)} | set(path) | {(at[0], at[1], t) for t in range(at[2], steps + 1)}
        links += [(p, q, False) for p, q in zip([(*u, pre), *path], path)]
        flags[iu], outs[iu] = goal["frame"], at[:2]
        own = {(p, q) for p, q, _ in links}
    else:
        chain = [(*u, path[0][2] if path else at[2]), *path]
        links += [(p, q, False) for p, q in zip(chain, path)]
        cells[iu] |= set(path)
        own = {(p, q) for p, q, _ in links}
        if kind == "wire":
            links.append((chain[-1], at, goal["hadamard"]))
            wires.append((iu, slots.index(tuple(goal["to"])), chain[-1], at, goal["hadamard"]))
        else:
            k[iu] = 1 if kind == "t" else 2
            links.append((chain[-1], at, False))
            inject.append((kind.upper(), chain[-1], at))
            if kind == "t":
                fix, src = go({"kind": "s"}, pre + need + 1)
                chain = [(*u, fix[0][2] if fix else src[2]), *fix]
                more = [(p, q, False) for p, q in zip(chain, fix)]
                own |= {(p, q) for p, q, _ in more}
                links += [*more, (chain[-1], src, False)]
                cells[iu] |= set(fix)
                inject.append(("fix", chain[-1], src))
    pipes = [set() for _ in slots]
    for i, (x, y) in enumerate(slots):
        for t in range(1, steps):
            p, q = (x, y, t), (x, y, t + 1)
            column = i != iu or kind != "turn" or t < pre or (outs[iu] == (x, y) and t >= at[2])
            if column and p in cells[i] and q in cells[i]:
                pipes[i].add((p, q))
    links += [(p, q, False) for s in pipes for p, q in s]
    pipes[iu] |= own
    ks = kinds(set().union(*cells), links, [((x, y, 1), f) for (x, y), f in zip(slots, frames)])
    port = {tuple(t["pos"]): i for i, t in enumerate(b["t_ports"])}
    return {
        "format": "lattice-schedule", "version": 5, "steps": steps,
        "volume": (b["width"] * b["height"] + 15 * len(b["t_ports"])) * steps,
        "board": {**b, "inputs": [list(p) for p in slots], "outputs": [list(p) for p in outs],
                  "t_ports": [{**t, "period": 1} for t in b["t_ports"]]},
        "diagram": {
            "format": "lattice-diagram", "version": 1, "spiders": [{"id": i, "k": x} for i, x in enumerate(k)],
            "wires": [{"id": 0, "a": a, "b": c, "hadamard": h} for a, c, _, _, h in wires],
            "inputs": [{"qubit": i, "spider": i, "hadamard": bool(f)} for i, f in enumerate(frames)],
            "outputs": [{"qubit": i, "spider": i, "hadamard": bool(f)} for i, f in enumerate(flags)],
            "corr": [[] for _ in slots], "odd_corr": [[] for _ in slots]},
        "spiders": [{"cells": sorted(c), "pipes": sorted(p), "kinds": [ks[x] for x in sorted(c)]}
                    for c, p in zip(cells, pipes)],
        "wires": [{"wire": 0, "a": p, "b": q} for _, _, p, q, _ in wires],
        "injections": [{"kind": w, "spider": iu, "cell": c, "from": list(s[:2]),
                        **({"source": port[s[:2]]} if w == "T" else {})} for w, c, s in inject],
    }


def cases(b):
    slots = [(x, y) for y, r in enumerate(b["tiles"]) for x, c in enumerate(r) if c == "S"]
    for u in slots:
        for f in (0, 1):
            goals = [{"kind": "s"}, {"kind": "turn", "frame": 1 - f}] + ([{"kind": "t"}] if b["t_ports"] else [])
            goals += [{"kind": "wire", "to": v, "frame": g, "hadamard": h}
                      for v in slots if v != u for g in (0, 1) for h in (False, True)]
            for g in goals:
                frames = [0] * len(slots)
                frames[slots.index(u)] = f
                if g["kind"] == "wire":
                    frames[slots.index(g["to"])] = g["frame"]
                yield u, frames, g


@pytest.mark.parametrize("cols,rows", list(itertools.product(("single", "paired"), repeat=2)))
def test_every_route_is_a_valid_schedule(cols, rows):
    n = 0
    for c, r, t in ((2, 2, 1), (4, 2, 2), (4, 4, 4)):
        b = core.board_family(cols=cols, rows=rows, c=c, r=r, inputs=1, outputs=0, t_factories=t, period=10)
        needs = core.fresh_needs(b)
        for u, frames, g in cases(b):
            name = ("hadamard" if g["hadamard"] else "plain") if g["kind"] == "wire" else g["kind"]
            f = schedule(b, frames, u, g, needs[name])
            assert check_volume(f) == [], (core.board_render(b), u, frames, g)
            n += 1
    assert n > 1000


def test_the_check_notices_a_wrong_frame():
    b = core.board_family(cols="single", rows="single", c=2, r=2, inputs=1, outputs=0, t_factories=1, period=10)
    u, frames, g = next(x for x in cases(b) if x[2]["kind"] == "wire" and x[2]["hadamard"])
    f = schedule(b, frames, u, g, 3)
    assert check_volume(f) == []
    f["diagram"]["wires"][0]["hadamard"] = False
    assert check_volume(f)


def test_a_board_without_routes_is_named():
    # Lanes along x only: a column that turns its sides to y reaches nothing.
    b = {"format": "lattice-board", "version": 4, "width": 3, "height": 1, "tiles": ["S.S"],
         "inputs": [[0, 0]], "outputs": [], "t_ports": []}
    assert core.board_check(b) == []
    with pytest.raises(ValueError, match="no route"):
        core.fresh_needs(b)
