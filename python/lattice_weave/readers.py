"""Readers for board (``lattice-board``) and diagram (``lattice-diagram``)
files, written from the spec independently of the Rust core."""

from __future__ import annotations

from typing import Any

# Tiles a T factory takes up beside the board, counted in the volume.
FACTORY_TILES = 15


def volume(width: int, height: int, t_factories: int, steps: int, free_t: bool = False) -> int:
    """The cost of a schedule: the board's tiles and its T factories' (none
    with free T states), times the steps."""
    return (width * height + (0 if free_t else FACTORY_TILES * t_factories)) * steps


class Board:
    def __init__(self, b: dict[str, Any]):
        if b.get("format") != "lattice-board" or b.get("version") != 4:
            raise ValueError("not a lattice-board version 4")
        self.w = int(b["width"])
        self.h = int(b["height"])
        rows = b["tiles"]
        if len(rows) != self.h or any(len(r) != self.w for r in rows):
            raise ValueError("tiles do not match width and height")
        self.tiles = "".join(rows)
        self.inputs = [self.idx(p) for p in b["inputs"]]
        self.outputs = [self.idx(p) for p in b["outputs"]]
        # (port tile, period): a T factory, off the board beside its port,
        # holds one state: empty at the start, full `period` steps after it
        # was emptied.
        self.t_ports = [(self.idx(t["pos"]), int(t["period"])) for t in b["t_ports"]]
        # T states are free, and their S fixes are made off the board.
        self.free_t = bool(b.get("free_t"))

    def idx(self, p) -> int:
        x, y = int(p[0]), int(p[1])
        if not (0 <= x < self.w and 0 <= y < self.h):
            raise ValueError(f"position {p} is off the board")
        return y * self.w + x

    def xy(self, i: int) -> tuple[int, int]:
        return i % self.w, i // self.w


class Diagram:
    def __init__(self, d: dict[str, Any]):
        if d.get("format") != "lattice-diagram" or d.get("version") != 1:
            raise ValueError("not a lattice-diagram version 1")
        self.raw = d
        self.k = [int(s["k"]) for s in d["spiders"]]
        self.n = len(self.k)
        self.wires = [(int(w["a"]), int(w["b"]), bool(w["hadamard"])) for w in d["wires"]]
        self.inputs = [(int(e["spider"]), bool(e["hadamard"])) for e in d["inputs"]]
        self.outputs = [(int(e["spider"]), bool(e["hadamard"])) for e in d["outputs"]]
        self.corr = [set(c) for c in d["corr"]]
        self.odd = [set(c) for c in d["odd_corr"]]
        if len(self.corr) != self.n or len(self.odd) != self.n:
            raise ValueError("corr and odd_corr need one entry per spider")
        for a, b, _ in self.wires:
            if not (0 <= a < self.n and 0 <= b < self.n) or a == b:
                raise ValueError(f"bad wire ({a}, {b})")
        self.is_output = [False] * self.n
        for v, _ in self.outputs:
            self.is_output[v] = True
        self.legs = [0] * self.n
        for a, b, _ in self.wires:
            self.legs[a] += 1
            self.legs[b] += 1
        for v, _ in self.inputs + self.outputs:
            self.legs[v] += 1
        # R10: t waits for every s with t in corr(s). R13: non-output v waits
        # for every s != v with v in corr(s) or Odd(corr(s)).
        self.r10 = [set() for _ in range(self.n)]
        self.r13 = [set() for _ in range(self.n)]
        for s in range(self.n):
            for t in self.corr[s]:
                self.r10[t].add(s)
            for v in self.corr[s] | self.odd[s]:
                if v != s and not self.is_output[v]:
                    self.r13[v].add(s)

    def needs_t(self, v: int) -> bool:
        return self.k[v] % 2 == 1

    def needs_s(self, v: int) -> bool:
        return self.k[v] in (2, 6)
