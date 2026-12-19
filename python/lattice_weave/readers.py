"""Readers for board (``lattice-board``) and diagram (``lattice-diagram``)
files, written from the spec independently of the Rust core."""

from __future__ import annotations

from typing import Any


class Board:
    def __init__(self, b: dict[str, Any]):
        if b.get("format") != "lattice-board" or b.get("version") != 1:
            raise ValueError("not a lattice-board version 1")
        self.w = int(b["width"])
        self.h = int(b["height"])
        rows = b["tiles"]
        if len(rows) != self.h or any(len(r) != self.w for r in rows):
            raise ValueError("tiles do not match width and height")
        self.tiles = "".join(rows)
        self.inputs = [self.idx(p) for p in b["inputs"]]
        self.outputs = [self.idx(p) for p in b["outputs"]]
        self.t_ports = [
            (self.idx(t["pos"]), int(t["rate"]), int(t["storage"]), int(t["initial_stock"])) for t in b["t_ports"]
        ]
        self.s_sources = [self.idx(s["pos"]) for s in b["s_sources"]]

    def idx(self, p) -> int:
        x, y = int(p[0]), int(p[1])
        if not (0 <= x < self.w and 0 <= y < self.h):
            raise ValueError(f"position {p} is off the board")
        return y * self.w + x

    def xy(self, i: int) -> tuple[int, int]:
        return i % self.w, i // self.w

    def kind(self, i: int) -> str:
        return self.tiles[i]

    def neighbours(self, i: int):
        x, y = self.xy(i)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            if 0 <= x + dx < self.w and 0 <= y + dy < self.h:
                yield (y + dy) * self.w + x + dx

    def validity(self) -> list[str]:
        """B1--B4."""
        errs = []
        lanes = [i for i, c in enumerate(self.tiles) if c == "."]
        if lanes:
            seen = {lanes[0]}
            todo = [lanes[0]]
            while todo:
                for j in self.neighbours(todo.pop()):
                    if self.tiles[j] == "." and j not in seen:
                        seen.add(j)
                        todo.append(j)
            if len(seen) != len(lanes):
                errs.append("B1: lanes are not connected")
        for i, c in enumerate(self.tiles):
            if c == "S":
                x, y = self.xy(i)
                vert = any(0 <= y + d < self.h and self.tiles[(y + d) * self.w + x] == "." for d in (-1, 1))
                horiz = any(0 <= x + d < self.w and self.tiles[y * self.w + x + d] == "." for d in (-1, 1))
                if not (vert and horiz):
                    errs.append(f"B2: slot {self.xy(i)} lacks a lane on one edge type")
        for p, *_ in self.t_ports:
            x, y = self.xy(p)
            if self.tiles[p] != "." or not (x in (0, self.w - 1) or y in (0, self.h - 1)):
                errs.append(f"B3: T port {self.xy(p)} is not an edge lane")
        for p in self.s_sources:
            if self.tiles[p] != ".":
                errs.append(f"B3: S source {self.xy(p)} is not a lane")
        io = self.inputs + self.outputs
        if any(self.tiles[p] != "S" for p in io) or len(set(io)) != len(io):
            errs.append("B4: input and output tiles must be distinct slots")
        return errs


class Diagram:
    def __init__(self, d: dict[str, Any]):
        if d.get("format") != "lattice-diagram" or d.get("version") != 1:
            raise ValueError("not a lattice-diagram version 1")
        self.raw = d
        self.k = [int(s["k"]) for s in d["spiders"]]
        # "Z" or "X" per spider (a recoloured diagram, as the packer writes it).
        self.colour = [s.get("colour", "Z") for s in d["spiders"]]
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
