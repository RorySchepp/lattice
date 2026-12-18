"""M5: the checker (spec, "Checker").

Decides whether a finished schedule is correct. It shares no code with the
environment (the Rust core): everything here is re-derived from the spec and
from the schedule file, which embeds its board and diagram.

Stages, each reporting findings ``{"rule", "message", "at"}`` in the format
the viewer reads (``at`` may give ``step``, ``merge``, ``patch``, ``spider``
and ``tile``):

1. Format and board checks (B1--B4).
2. Board replay with rules R1--R11 and R13: factory timers and stock,
   reserved output tiles, locked holders, forced fix merges at the start of
   their step, and the piece rules.
3. Rebuild: every merge is one green spider node, patches are chains of wire
   segments between the merges that touch them, a rough touch puts a
   Hadamard on that leg; nodes joined by plain segments are fused. Every
   fused group must hold exactly one spider's pieces with the right phase,
   and the result must equal the diagram.
4. Matrix comparison of the rebuilt diagram with the circuit (up to 8 qubits).
5. Sampling: random outcomes for every measurement, the frame rules of the
   spec ("Pauli frame and corrections") and the conditional fixes; the
   rebuilt diagram with the phases those outcomes really give, corrected by
   the reported output Paulis, must equal the circuit.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict, deque
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable

FORMAT = "lattice-schedule"
VERSION = 1
MAX_FINDINGS = 200

Finding = dict[str, Any]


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


class Checker:
    def __init__(self, s: dict[str, Any]):
        self.s = s
        self.out: list[Finding] = []
        self.at: dict[str, int] = {}

    def bad(self, rule: str, message: str, **at: int | None) -> None:
        if len(self.out) >= MAX_FINDINGS:
            return
        loc = {**self.at, **{k: v for k, v in at.items() if v is not None}}
        self.out.append({"rule": rule, "message": message, "at": loc})

    # ------------------------------------------------------------ loading
    def load(self) -> bool:
        s = self.s
        if s.get("format") != FORMAT or s.get("version") != VERSION:
            self.bad("Format", "not a lattice-schedule version 1")
            return False
        try:
            self.b = Board(s["board"])
            self.d = Diagram(s["diagram"])
        except (KeyError, ValueError, TypeError) as e:
            self.bad("Format", f"embedded board or diagram: {e}")
            return False
        for e in self.b.validity():
            self.bad("Board", e)
        if s.get("fixes") not in ("reserved", "external"):
            self.bad("Format", f"unknown fix handling {s.get('fixes')!r}")
        self.reserved = s.get("fixes") == "reserved"
        self.steps = int(s.get("steps", 0))
        if s.get("volume") != self.b.w * self.b.h * self.steps:
            self.bad("Format", "volume is not W*H*N", step=self.steps)
        if not s.get("complete"):
            self.bad("Complete", "the schedule is marked incomplete")
        if len(self.b.inputs) != len(self.d.inputs) or len(self.b.outputs) != len(self.d.outputs):
            self.bad("Format", "board and diagram disagree on the number of inputs or outputs")
            return False
        return True

    # ------------------------------------------------------------ replay
    def replay(self) -> None:
        s, b, d = self.s, self.b, self.d
        P = s["patches"]
        n = d.n
        self.ok_patches = True
        # Patches: shape and placement.
        for i, p in enumerate(P):
            self.at = {"step": p.get("created", 0), "patch": i, "spider": p.get("spider")}
            if p.get("id") != i:
                self.bad("Format", f"patch {i} has id {p.get('id')}")
                self.ok_patches = False
            try:
                t = b.idx(p["tile"])
            except (ValueError, KeyError, IndexError):
                self.bad("Format", f"patch {i} is off the board")
                self.ok_patches = False
                continue
            p["_tile"] = t
            if not (0 <= p.get("spider", -1) < n):
                self.bad("Format", f"patch {i} names spider {p.get('spider')}")
                self.ok_patches = False
                continue
            if b.kind(t) != "S":
                self.bad("R4", f"patch {i} rests on a non-slot tile", tile=t)
            kind = p.get("kind")
            q = p.get("qubit")
            if kind == "input":
                if q is None or not (0 <= q < len(b.inputs)) or b.inputs[q] != t or p["created"] != 0 or d.inputs[q][0] != p["spider"]:
                    self.bad("Format", f"input patch {i} does not match its input")
            elif kind == "output":
                if q is None or not (0 <= q < len(b.outputs)) or b.outputs[q] != t or d.outputs[q][0] != p["spider"]:
                    self.bad("R8", f"output patch {i} is not on its own output tile", tile=t)
                if p.get("removed") is not None:
                    self.bad("R8", f"output patch {i} was removed")
            elif kind in ("holder", "copy"):
                if t in b.outputs:
                    self.bad("R8", f"patch {i} rests on a reserved output tile", tile=t)
                if not (1 <= p["created"] <= max(self.steps, 1)):
                    self.bad("Format", f"patch {i} created in step {p['created']}")
                if kind == "copy":
                    w = p.get("wire")
                    if w is None or not (0 <= w < len(d.wires)) or p["spider"] not in d.wires[w][:2]:
                        self.bad("Format", f"copy {i} is not tagged with a wire of its spider")
                        self.ok_patches = False
            else:
                self.bad("Format", f"patch {i} has unknown kind {kind!r}")
                self.ok_patches = False
            r = p.get("removed")
            if r is not None and r < max(p["created"], 1):
                self.bad("Format", f"patch {i} removed before it was created")
        if not self.ok_patches:
            return
        # One patch per tile at a time; a slot freed in a step is not reused in it.
        by_tile = defaultdict(list)
        for p in P:
            by_tile[p["_tile"]].append(p)
        for t, ps in by_tile.items():
            ps.sort(key=lambda p: (p["created"], p["id"]))
            for x, y in zip(ps, ps[1:]):
                self.at = {"step": y["created"], "patch": y["id"], "tile": t}
                if x.get("removed") is None:
                    self.bad("R4", f"patches {x['id']} and {y['id']} share a tile")
                elif y["created"] <= x["removed"]:
                    self.bad("R4", f"patch {y['id']} created in step {y['created']} on a slot in use until step {x['removed']}")

        made = [1 if p["kind"] == "input" else 0 for p in P]
        opens_by_step = defaultdict(list)
        for o in s["opens"]:
            self.at = {"step": o["step"], "spider": o["spider"], "patch": o["patch"]}
            i = o["patch"]
            if not (0 <= i < len(P)) or P[i]["kind"] != "holder" or P[i]["spider"] != o["spider"] or P[i]["created"] != o["step"]:
                self.bad("Format", f"open of spider {o['spider']} does not match patch {i}")
                continue
            made[i] += 1
            opens_by_step[o["step"]].append(o)
        closes_by_step = defaultdict(list)
        close_step: list[int | None] = [None] * n
        for c in s["closes"]:
            v = c["spider"]
            self.at = {"step": c["step"], "spider": v, "patch": c.get("patch")}
            if not (0 <= v < n):
                self.bad("Format", f"close of unknown spider {v}")
                continue
            if close_step[v] is not None:
                self.bad("Format", f"spider {v} closed twice")
                continue
            close_step[v] = c["step"]
            closes_by_step[c["step"]].append(c)
            h = c.get("patch")
            if h is not None and (not (0 <= h < len(P)) or P[h]["kind"] != "holder" or P[h]["spider"] != v or P[h].get("removed") != c["step"]):
                self.bad("Format", f"close of spider {v}: patch {h} is not its holder removed in that step")

        def closed_before(v: int, step: int) -> bool:
            return close_step[v] is not None and close_step[v] < step

        # Replay state.
        holder: list[int | None] = [None] * n
        closed = [False] * n
        wire_done = [0] * len(d.wires)
        in_done = [0] * len(d.inputs)
        out_done = [0] * len(d.outputs)
        live_copy: dict[int, int] = {}  # wire -> copy patch
        t_step: list[list[int]] = [[] for _ in range(n)]
        s_count = [0] * n
        fix_at: dict[tuple[int, int], int] = {}  # (spider, step) -> merge
        legs_left = list(d.legs)
        port_takes: dict[tuple[int, int], int] = defaultdict(int)
        consumed_by: dict[int, int] = {}
        merges = s["merges"]
        mi = 0
        prev = 0
        for mi_check, m in enumerate(merges):
            if not (1 <= m.get("step", 0) <= self.steps) or m["step"] < prev:
                self.at = {"merge": mi_check, "step": m.get("step")}
                self.bad("Format", f"merge {mi_check}: step out of order or range")
                return
            prev = m["step"]

        def remove_holder(v: int) -> None:
            holder[v] = None

        def check_close_conditions(v: int, step: int, how: str) -> None:
            if legs_left[v] != 0:
                self.bad("R7", f"spider {v} closed by {how} with legs unrealised")
            if d.needs_t(v) and not t_step[v]:
                self.bad("R11", f"spider {v} closed by {how} without its T state")
            if d.needs_s(v) and s_count[v] == 0:
                self.bad("R11", f"spider {v} closed by {how} without its S state")
            if self.reserved and any(ts >= step - 1 for ts in t_step[v]):
                self.bad("R9", f"spider {v} closed by {how} while its holder is locked or its fix pending")
            if not d.is_output[v]:
                late = [u for u in d.r13[v] if not closed_before(u, step)]
                if late:
                    self.bad("R13", f"spider {v} closed by {how} before spider {late[0]}, whose corrections reach it")

        for step in range(1, self.steps + 1):
            used_tiles: set[int] = set()
            touched: set[int] = set()
            ports_used: set[int] = set()
            sources_used: set[int] = set()
            for o in opens_by_step.get(step, []):
                v = o["spider"]
                self.at = {"step": step, "spider": v, "patch": o["patch"]}
                if closed[v]:
                    self.bad("Format", f"spider {v} opened after it closed")
                if holder[v] is not None:
                    self.bad("Format", f"spider {v} opened while it has a holder")
                holder[v] = o["patch"]
            seen_non_fix = False
            while mi < len(merges) and merges[mi]["step"] == step:
                m = merges[mi]
                self._merge(
                    mi, m, step, used_tiles, touched, ports_used, sources_used, holder, closed, wire_done, in_done,
                    out_done, live_copy, t_step, s_count, fix_at, legs_left, port_takes, consumed_by, made,
                    close_step, closed_before, check_close_conditions, seen_non_fix,
                )
                if m.get("kind") != "fix":
                    seen_non_fix = True
                mi += 1
            for c in closes_by_step.get(step, []):
                v = c["spider"]
                self.at = {"step": step, "spider": v, "patch": c.get("patch")}
                h = c.get("patch")
                if closed[v]:
                    continue  # closed by a last-use piece or the no-holder exception, checked there
                if h is None:
                    self.bad("Format", f"spider {v} closed without a holder and without the no-holder exception")
                    continue
                if h in consumed_by:
                    self.bad("R7", f"spider {v}: holder {h} consumed without closing it there")
                    continue
                if holder[v] != h:
                    self.bad("Format", f"spider {v} closed with patch {h}, which is not its holder")
                check_close_conditions(v, step, "Close")
                closed[v] = True
                remove_holder(v)
            # Every patch alive at the end of the step rests on a slot: patches
            # never move, and their tiles were checked above.
        if mi < len(merges):
            self.at = {"merge": mi}
            self.bad("Format", "merges after the last step")

        # Factories (R3/R6): stock at the start of each step.
        for pi, (pos, rate, storage, init) in enumerate(b.t_ports):
            stock, timer = init, rate
            for step in range(1, self.steps + 1):
                k = port_takes.get((pi, step), 0)
                if k > stock:
                    self.at = {"step": step, "tile": pos}
                    self.bad("R3", f"T port {pi} gives {k} T states in step {step} with {stock} in stock")
                stock -= min(k, stock)
                timer = max(timer - 1, 0)
                if timer == 0:
                    stock = min(stock + 1, storage)
                    timer = rate

        # Completeness and over-time rules.
        self.at = {}
        for i, c in enumerate(made):
            if c != 1:
                self.bad("Format", f"patch {i} created {c} times", patch=i, step=P[i]["created"])
        for wi, c in enumerate(wire_done):
            if c != 1:
                self.bad("Complete", f"wire {wi} realised {c} times", spider=d.wires[wi][0])
        for q, c in enumerate(in_done):
            if c != 1:
                self.bad("Complete", f"input {q} consumed {c} times", spider=d.inputs[q][0])
        for q, c in enumerate(out_done):
            if c != 1:
                self.bad("Complete", f"output {q} created {c} times", spider=d.outputs[q][0])
        for v in range(n):
            if not closed[v]:
                self.bad("Complete", f"spider {v} never closed", spider=v, step=self.steps)
            nt = len(t_step[v])
            if nt != (1 if d.needs_t(v) else 0):
                self.bad("R11", f"spider {v} has {nt} T states for k = {d.k[v]}", spider=v)
            if s_count[v] != (1 if d.needs_s(v) else 0):
                self.bad("R11", f"spider {v} has {s_count[v]} S states for k = {d.k[v]}", spider=v)
            for ts in t_step[v]:
                if self.reserved and (v, ts + 1) not in fix_at:
                    self.bad("R9", f"T piece of spider {v} in step {ts} has no fix merge in step {ts + 1}", spider=v, step=ts)
        for p in P:
            if p["kind"] in ("holder", "copy") and p.get("removed") is None:
                self.bad("Complete", f"{p['kind']} {p['id']} left on the board at the end", patch=p["id"], step=self.steps)
        self.close_step = close_step
        self.consumed_by = consumed_by

    def _merge(self, mi, m, step, used_tiles, touched, ports_used, sources_used, holder, closed, wire_done, in_done,
               out_done, live_copy, t_step, s_count, fix_at, legs_left, port_takes, consumed_by, made, close_step,
               closed_before, check_close_conditions, seen_non_fix) -> None:
        b, d, P = self.b, self.d, self.s["patches"]
        v = m.get("owner", -1)
        kind = m.get("kind")
        self.at = {"step": step, "merge": mi, "spider": v}
        tag = f"merge {mi} ({kind} of {v})"
        if not (0 <= v < d.n):
            self.bad("Format", f"{tag}: no such spider")
            return
        if kind not in ("piece", "split", "move", "fix"):
            self.bad("Format", f"{tag}: unknown kind")
            return
        if closed[v]:
            self.bad("Format", f"{tag}: its spider is already closed")
        # R1: a non-empty connected set of lane tiles; R5: no tile shared.
        region = m.get("region", [])
        if not region:
            self.bad("R1", f"{tag}: empty region")
        ok_region = True
        for t in region:
            if not (0 <= t < b.w * b.h) or b.kind(t) != ".":
                self.bad("R1", f"{tag}: region tile {t} is not a lane", tile=t if 0 <= t < b.w * b.h else None)
                ok_region = False
            elif t in used_tiles:
                self.bad("R5", f"{tag}: lane tile {t} is used by two merges in the step", tile=t)
            used_tiles.add(t)
        rs = set(region)
        if region and ok_region:
            seen = {region[0]}
            todo = [region[0]]
            while todo:
                for j in b.neighbours(todo.pop()):
                    if j in rs and j not in seen:
                        seen.add(j)
                        todo.append(j)
            if len(seen) != len(rs):
                self.bad("R1", f"{tag}: region is not connected")
        # Contacts: R2 placement, R4 existence, R5 one merge per patch.
        contacts = m.get("contacts", [])
        for c in contacts:
            i = c.get("patch", -1)
            if not (0 <= i < len(P)):
                self.bad("Format", f"{tag}: no patch {i}")
                return
            p = P[i]
            self.at["patch"] = i
            if i in touched:
                self.bad("R5", f"{tag}: patch {i} is touched by two merges in the step")
            touched.add(i)
            eff = c.get("effect")
            if eff == "create":
                if p["created"] != step:
                    self.bad("Format", f"{tag}: creates patch {i}, recorded as created in step {p['created']}")
                made[i] += 1
            else:
                if not (p["created"] < step or (p["kind"] == "holder" and p["created"] == step and self._opened(i))):
                    self.bad("R4", f"{tag}: touches patch {i} before it exists")
                if p.get("removed") is not None and p["removed"] < step:
                    self.bad("R4", f"{tag}: touches patch {i} after it was removed")
                if eff == "consume" and p.get("removed") != step:
                    self.bad("Format", f"{tag}: consumes patch {i}, recorded as removed in step {p.get('removed')}")
            x, y = b.xy(p["_tile"])
            if c.get("edge") == "smooth":
                near = [(x, y - 1), (x, y + 1)]
            elif c.get("edge") == "rough":
                near = [(x - 1, y), (x + 1, y)]
            else:
                self.bad("Format", f"{tag}: contact edge {c.get('edge')!r}")
                near = []
            if near and not any(0 <= a < b.w and 0 <= bb < b.h and bb * b.w + a in rs for a, bb in near):
                self.bad("R2", f"{tag}: no region tile on the {c.get('edge')} edge of patch {i}", tile=p["_tile"])
        self.at.pop("patch", None)
        # Locked holders: a T piece of t in step n locks t's holder in n and n+1.
        for c in contacts:
            p = P[c["patch"]]
            if p["kind"] == "holder":
                u = p["spider"]
                if self.reserved and (step - 1) in t_step[u] and not (kind == "fix" and u == v):
                    self.bad("R9", f"{tag}: touches the holder of {u}, locked for its fix", patch=p["id"])
        # R3/R6: ports.
        tp, ss = m.get("t_port"), m.get("s_source")
        if tp is not None:
            if not (0 <= tp < len(b.t_ports)):
                self.bad("Format", f"{tag}: no T port {tp}")
                tp = None
            else:
                if b.t_ports[tp][0] not in rs:
                    self.bad("R3", f"{tag}: T port {tp} is not in the region", tile=b.t_ports[tp][0])
                if tp in ports_used:
                    self.bad("R6", f"{tag}: T port {tp} used by two merges in the step")
                ports_used.add(tp)
                port_takes[(tp, step)] += 1
        if ss is not None:
            if not (0 <= ss < len(b.s_sources)):
                self.bad("Format", f"{tag}: no S source {ss}")
                ss = None
            else:
                if b.s_sources[ss] not in rs:
                    self.bad("R3", f"{tag}: S source {ss} is not in the region", tile=b.s_sources[ss])
                if ss in sources_used:
                    self.bad("R6", f"{tag}: S source {ss} gives two S states in the step")
                sources_used.add(ss)
        realises = m.get("realises", [])

        def holder_touch(c) -> bool:
            return c.get("effect") == "touch" and c.get("edge") == "smooth" and c["patch"] == holder[v]

        if kind == "fix":
            if not self.reserved:
                self.bad("R9", f"{tag}: fix merge with external fixes")
            if seen_non_fix:
                self.bad("R9", f"{tag}: fix merge after the step's first other merge")
            if (step - 1) not in t_step[v]:
                self.bad("R9", f"{tag}: no T piece of {v} in the step before")
            if (v, step) in fix_at:
                self.bad("R9", f"{tag}: second fix merge of {v} in the step")
            fix_at[(v, step)] = mi
            if tp is not None or ss is None or realises or len(contacts) != 1 or not holder_touch(contacts[0]):
                self.bad("R9", f"{tag}: a fix merge touches only its holder (smooth) and one S source")
            return
        if kind == "split":
            ok = tp is None and ss is None and not realises and len(contacts) == 2
            if ok:
                h, cp = sorted(contacts, key=lambda c: c.get("effect") != "touch")
                p = P[cp["patch"]]
                ok = holder_touch(h) and cp.get("effect") == "create" and cp.get("edge") == "smooth" and p["kind"] == "copy" and p["spider"] == v
                if ok:
                    w = p["wire"]
                    if wire_done[w]:
                        self.bad("R7", f"{tag}: copy tagged with wire {w}, already realised", patch=p["id"])
                    if w in live_copy:
                        self.bad("R7", f"{tag}: a second copy for wire {w}", patch=p["id"])
                    live_copy[w] = p["id"]
            if not ok:
                self.bad("R7", f"{tag}: a split touches its holder (smooth) and creates one copy of its spider")
            return
        if kind == "move":
            ok = tp is None and ss is None and not realises and len(contacts) == 2
            if ok:
                old, new = sorted(contacts, key=lambda c: c.get("effect") != "consume")
                po, pn = P[old["patch"]], P[new["patch"]]
                ok = (
                    old.get("effect") == "consume" and new.get("effect") == "create"
                    and old.get("edge") == "smooth" and new.get("edge") == "smooth"
                    and po["kind"] in ("holder", "copy") and pn["kind"] == po["kind"]
                    and po["spider"] == v and pn["spider"] == v and po.get("wire") == pn.get("wire")
                )
                if ok:
                    consumed_by[po["id"]] = mi
                    if po["kind"] == "holder":
                        if holder[v] != po["id"]:
                            self.bad("R7", f"{tag}: moves a holder that is not the current one")
                        holder[v] = pn["id"]
                    else:
                        w = po["wire"]
                        if live_copy.get(w) != po["id"]:
                            self.bad("R7", f"{tag}: moves a copy that is not live")
                        live_copy[w] = pn["id"]
            if not ok:
                self.bad("R7", f"{tag}: a move consumes a holder or copy of its spider and creates its replacement, both smooth")
            return

        # ---- piece
        t = v
        items: list[tuple[str, int]] = []
        has_holder = holder[t] is not None
        touched_holder = False
        closes_now: list[tuple[int, int]] = []
        for c in contacts:
            p = P[c["patch"]]
            eff, edge = c.get("effect"), c.get("edge")
            self.at["patch"] = p["id"]
            if eff == "touch":
                if holder_touch(c):
                    touched_holder = True
                else:
                    self.bad("R7", f"{tag}: touches patch {p['id']}, which is not its holder on the smooth edge")
                continue
            if eff == "consume" and p["kind"] == "copy":
                w = p["wire"]
                a, bb, had = d.wires[w]
                if t not in (a, bb) or p["spider"] == t:
                    self.bad("R7", f"{tag}: consumes copy {p['id']} of wire {w}, which is not a wire to it")
                    continue
                if live_copy.get(w) != p["id"]:
                    self.bad("R7", f"{tag}: consumes copy {p['id']}, which is not the live copy of wire {w}")
                live_copy.pop(w, None)
                if edge != ("rough" if had else "smooth"):
                    self.bad("R2", f"{tag}: wire {w} is touched on the {edge} edge but {'has' if had else 'has no'} Hadamard")
                consumed_by[p["id"]] = mi
                items.append(("wire", w))
            elif eff == "consume" and p["kind"] == "holder":
                sp = p["spider"]
                ws = [w for w in self._wires_between(sp, t) if not wire_done[w]]
                if sp == t or not ws or holder[sp] != p["id"]:
                    self.bad("R7", f"{tag}: consumes holder {p['id']} of {sp}, which is not a last use for a wire to it")
                    continue
                w = ws[0]
                had = d.wires[w][2]
                if edge != ("rough" if had else "smooth"):
                    self.bad("R2", f"{tag}: wire {w} is touched on the {edge} edge but {'has' if had else 'has no'} Hadamard")
                if legs_left[sp] != 1:
                    self.bad("R7", f"{tag}: holder of {sp} given before its last use")
                consumed_by[p["id"]] = mi
                items.append(("wire", w))
                closes_now.append((sp, p["id"]))
            elif eff == "consume" and p["kind"] == "input":
                q = p["qubit"]
                if d.inputs[q][0] != t:
                    self.bad("R7", f"{tag}: consumes input {q}, which is not its own")
                    continue
                if edge != ("rough" if d.inputs[q][1] else "smooth"):
                    self.bad("R2", f"{tag}: input {q} touched on the wrong edge")
                consumed_by[p["id"]] = mi
                items.append(("input", q))
            elif eff == "create" and p["kind"] == "output":
                q = p["qubit"]
                if d.outputs[q][0] != t:
                    self.bad("R8", f"{tag}: creates output {q}, which is not its own")
                    continue
                if edge != ("rough" if d.outputs[q][1] else "smooth"):
                    self.bad("R2", f"{tag}: output {q} created on the wrong edge")
                items.append(("output", q))
            else:
                self.bad("R7", f"{tag}: may not {eff} a {p['kind']} patch")
        self.at.pop("patch", None)
        claimed = sorted((next(iter(r)), next(iter(r.values()))) for r in realises)
        if sorted(items) != claimed:
            self.bad("R7", f"{tag}: realises {claimed}, but its legs give {sorted(items)}")
        for kind_, i in items:
            if kind_ == "wire":
                if wire_done[i]:
                    self.bad("R7", f"{tag}: wire {i} realised twice")
                wire_done[i] += 1
                a, bb, _ = d.wires[i]
                legs_left[a] -= 1
                legs_left[bb] -= 1
            elif kind_ == "input":
                in_done[i] += 1
                legs_left[t] -= 1
            else:
                out_done[i] += 1
                legs_left[t] -= 1
        if tp is not None:
            if not d.needs_t(t):
                self.bad("R11", f"{tag}: T state for k = {d.k[t]}")
            if not has_holder:
                self.bad("R7", f"{tag}: T piece without a holder")
            late = [s_ for s_ in d.r10[t] if not closed_before(s_, step)]
            if late:
                self.bad("R10", f"{tag}: T piece before spider {late[0]} closed")
            t_step[t].append(step)
        if ss is not None:
            if not d.needs_s(t):
                self.bad("R11", f"{tag}: S state for k = {d.k[t]}")
            s_count[t] += 1
        if not items and tp is None and ss is None:
            self.bad("R7", f"{tag}: a piece with nothing in it")
        if has_holder and not touched_holder:
            self.bad("R7", f"{tag}: a piece does not touch its spider's holder")
        # Holders given on their last use close their spider now.
        for sp, h in closes_now:
            if close_step[sp] != step:
                self.bad("R7", f"{tag}: holder {h} given without closing spider {sp} in this step")
            check_close_conditions(sp, step, "last use")
            closed[sp] = True
            holder[sp] = None
        # No-holder exception.
        if not has_holder:
            if tp is not None:
                pass  # reported above
            done = legs_left[t] == 0 and (not d.needs_s(t) or s_count[t] > 0) and not d.needs_t(t)
            if not done:
                self.bad("R7", f"{tag}: a piece without a holder must complete its spider")
            if close_step[t] != step:
                self.bad("R7", f"{tag}: a piece without a holder must close its spider at once")
            check_close_conditions(t, step, "the no-holder exception")
            closed[t] = True

    def _opened(self, i: int) -> bool:
        return any(o["patch"] == i for o in self.s["opens"])

    def _wires_between(self, a: int, b: int) -> list[int]:
        return [i for i, (x, y, _) in enumerate(self.d.wires) if {x, y} == {a, b}]

    # ------------------------------------------------------------ rebuild
    def rebuild(self) -> dict | None:
        """Rebuild the diagram from the merges. Returns the rebuilt graph
        (spider groups, Hadamard edges, boundaries) if it equals the diagram."""
        s, d = self.s, self.d
        P = s["patches"]
        merges = s["merges"]
        self.at = {}
        # Nodes: ("m", i) merge, ("o", p) Open, ("c", p) Close, ("in", q), ("out", q).
        owner: dict[tuple, int] = {}
        for i, m in enumerate(merges):
            owner[("m", i)] = m["owner"]
        opened = {o["patch"]: o["spider"] for o in s["opens"]}
        closed_by_close = {c["patch"]: c["spider"] for c in s["closes"] if c.get("patch") is not None and c["patch"] not in self.consumed_by}
        for p, v in opened.items():
            owner[("o", p)] = v
        for p, v in closed_by_close.items():
            owner[("c", p)] = v
        # Each patch's chain: (node, rough) in time order.
        touches: dict[int, list[tuple[int, bool, str]]] = defaultdict(list)
        for i, m in enumerate(merges):
            for c in m["contacts"]:
                touches[c["patch"]].append((i, c["edge"] == "rough", c["effect"]))
        edges: list[tuple[tuple, tuple, bool, int]] = []  # (node, node, hadamard, patch)
        for p in P:
            pid = p["id"]
            chain: list[tuple[tuple, bool]] = []
            if p["kind"] == "input":
                chain.append((("in", p["qubit"]), False))
            elif pid in opened:
                chain.append((("o", pid), False))
            for i, rough, _eff in sorted(touches.get(pid, [])):
                chain.append((("m", i), rough))
            if pid in closed_by_close:
                chain.append((("c", pid), False))
            elif p["kind"] == "output":
                chain.append((("out", p["qubit"]), False))
            for (a, ra), (bnode, rb) in zip(chain, chain[1:]):
                edges.append((a, bnode, ra != rb, pid))
        # Fuse along plain edges (boundaries are never fused).
        parent: dict[tuple, tuple] = {}

        def find(x):
            parent.setdefault(x, x)
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def is_boundary(x):
            return x[0] in ("in", "out")

        for node in owner:
            find(node)
        for a, bnode, had, _ in edges:
            if not had and not is_boundary(a) and not is_boundary(bnode):
                parent[find(a)] = find(bnode)
        groups: dict[tuple, list[tuple]] = defaultdict(list)
        for node in owner:
            groups[find(node)].append(node)
        # Phase-free two-legged groups of moves only are plain wires: drop them.
        group_of_spider: dict[int, tuple] = {}
        ok = True
        dropped: set[tuple] = set()
        for g, nodes in groups.items():
            owners = {owner[x] for x in nodes}
            if all(x[0] == "m" and merges[x[1]]["kind"] == "move" for x in nodes):
                deg = sum((find(a) == g) + (find(bb) == g) for a, bb, had, _ in edges if not (find(a) == g and find(bb) == g and not had))
                if deg == 2:
                    dropped.add(g)
                    continue
            if len(owners) != 1:
                ok = False
                first = min(x[1] for x in nodes if x[0] == "m") if any(x[0] == "m" for x in nodes) else None
                self.bad("Rebuild", f"pieces of spiders {sorted(owners)} fuse into one spider", merge=first,
                         step=merges[first]["step"] if first is not None else None)
                continue
            v = owners.pop()
            if v in group_of_spider:
                ok = False
                ms = [x[1] for x in nodes if x[0] == "m"]
                self.bad("Rebuild", f"spider {v} is built from two separate parts", spider=v,
                         merge=ms[0] if ms else None, step=merges[ms[0]]["step"] if ms else None)
                continue
            group_of_spider[v] = g
            # Phase: T, S and fixes.
            nt = sum(1 for x in nodes if x[0] == "m" and merges[x[1]]["kind"] == "piece" and merges[x[1]].get("t_port") is not None)
            ns = sum(1 for x in nodes if x[0] == "m" and merges[x[1]]["kind"] == "piece" and merges[x[1]].get("s_source") is not None)
            nf = sum(1 for x in nodes if x[0] == "m" and merges[x[1]]["kind"] == "fix")
            want_f = nt if self.reserved else 0
            if nt != (1 if d.needs_t(v) else 0) or ns != (1 if d.needs_s(v) else 0) or nf != want_f:
                ok = False
                self.bad("Rebuild", f"spider {v} gets {nt} T, {ns} S and {nf} fix merges for k = {d.k[v]}", spider=v)
        for v in range(d.n):
            if v not in group_of_spider:
                ok = False
                self.bad("Rebuild", f"spider {v} has no pieces", spider=v)
        if not ok:
            return None
        spider_of_group = {g: v for v, g in group_of_spider.items()}

        def end(x):
            if is_boundary(x):
                return x
            g = find(x)
            return ("v", spider_of_group[g]) if g in spider_of_group else ("drop", g)

        # Contract dropped wire groups.
        h_edges: dict[frozenset, list[tuple[bool, int]]] = defaultdict(list)
        pend: dict[tuple, list[tuple[tuple, bool, int]]] = defaultdict(list)
        for a, bnode, had, pid in edges:
            ea, eb = end(a), end(bnode)
            if ea == eb and not had:
                continue  # inside a spider
            if ea[0] == "drop" or eb[0] == "drop":
                if ea[0] == "drop":
                    pend[ea].append((eb, had, pid))
                if eb[0] == "drop":
                    pend[eb].append((ea, had, pid))
                continue
            h_edges[frozenset((ea, eb)) if ea != eb else frozenset((ea,))].append((had, pid))
        for g, ends in pend.items():
            (x, h1, p1), (y, h2, _p2) = ends
            h_edges[frozenset((x, y)) if x != y else frozenset((x,))].append((h1 != h2, p1))
        # Compare with the diagram.
        want: dict[frozenset, bool] = {}
        for wi, (a, bb, had) in enumerate(d.wires):
            want[frozenset((("v", a), ("v", bb)))] = had
        for q, (v, had) in enumerate(d.inputs):
            want[frozenset((("in", q), ("v", v)))] = had
        for q, (v, had) in enumerate(d.outputs):
            want[frozenset((("out", q), ("v", v)))] = had
        for key, es in h_edges.items():
            names = sorted(str(x) for x in key)
            pid = es[0][1]
            if len(key) == 1:
                ok = False
                self.bad("Rebuild", f"{names[0]} has a Hadamard self-loop", patch=pid, step=P[pid]["created"])
                continue
            if key not in want:
                ok = False
                self.bad("Rebuild", f"wire between {names} is not in the diagram", patch=pid, step=P[pid]["created"])
                continue
            if len(es) != 1:
                ok = False
                self.bad("Rebuild", f"wire between {names} built {len(es)} times", patch=pid, step=P[pid]["created"])
                continue
            if es[0][0] != want[key]:
                ok = False
                self.bad("Rebuild", f"wire between {names} has the wrong Hadamard", patch=pid, step=P[pid]["created"])
        for key in want:
            if key not in h_edges:
                ok = False
                names = sorted(str(x) for x in key)
                self.bad("Rebuild", f"diagram wire between {names} is not built")
        if not ok:
            return None
        return {"n": d.n, "edges": {k: es[0][0] for k, es in h_edges.items()}}

    # ------------------------------------------------------------ matrices
    def _graph(self, rb: dict, phase: list[int]):
        import pyzx as zx
        from pyzx.utils import EdgeType, VertexType

        g = zx.Graph()
        sp = [g.add_vertex(VertexType.Z, phase=Fraction(phase[v] % 8, 4)) for v in range(rb["n"])]
        nq_in = len(self.d.inputs)
        nq_out = len(self.d.outputs)
        ins = [g.add_vertex(VertexType.BOUNDARY, qubit=q, row=0) for q in range(nq_in)]
        outs = [g.add_vertex(VertexType.BOUNDARY, qubit=q, row=1) for q in range(nq_out)]

        def vid(x):
            if x[0] == "v":
                return sp[x[1]]
            return ins[x[1]] if x[0] == "in" else outs[x[1]]

        for key, had in rb["edges"].items():
            a, bnode = tuple(key)
            g.add_edge((vid(a), vid(bnode)), EdgeType.HADAMARD if had else EdgeType.SIMPLE)
        g.set_inputs(tuple(ins))
        g.set_outputs(tuple(outs))
        return g

    def circuit_matrix(self):
        import pyzx as zx

        qasm = self.d.raw.get("source", {}).get("qasm")
        if not qasm:
            return None
        return zx.Circuit.from_qasm(qasm).to_matrix()

    def matrix(self, rb: dict, U) -> None:
        import numpy as np

        M = self._graph(rb, self.d.k).to_matrix()
        if not _proportional(np, M, U):
            self.at = {"step": self.steps}
            self.bad("Matrix", "the rebuilt diagram does not implement the circuit")

    # ------------------------------------------------------------ sampling
    def frame(self, outcome: Callable[[tuple], bool]) -> tuple[list[int], dict[int, tuple[bool, bool]], list[dict]]:
        """Replay the measurements with the given outcomes: the phases each
        spider really gets (units of pi/4), the reported output corrections
        and the fix decisions, by the spec's frame rules."""
        s, d = self.s, self.d
        n = d.n
        ph = [0] * n
        x = [False] * n
        z = [d.k[v] in (4, 6) for v in range(n)]
        spider_of = {p["id"]: p["spider"] for p in s["patches"]}
        pending: dict[int, bool] = {}
        fixes = []
        consumed: set[int] = set()
        by_step_m = defaultdict(list)
        for i, m in enumerate(s["merges"]):
            by_step_m[m["step"]].append(i)
        by_step_c = defaultdict(list)
        for c in s["closes"]:
            by_step_c[c["step"]].append(c)
        for step in range(1, self.steps + 1):
            for i in by_step_m[step]:
                m = s["merges"][i]
                v = m["owner"]
                if m["kind"] == "fix":
                    if pending.pop(v, False):
                        o = outcome(("merge", i))
                        ph[v] += 2 + 4 * o
                        z[v] ^= o
                elif m.get("t_port") is not None:
                    o = outcome(("merge", i))
                    a = -1 if o else 1
                    ph[v] += a
                    r = ((-d.k[v] if x[v] else d.k[v]) - a) % 8
                    applied = r in (2, 6)
                    if r in (4, 6):
                        z[v] ^= True
                    fixes.append({"spider": v, "step": step, "r": r, "applied": applied})
                    if self.reserved:
                        pending[v] = applied
                    elif applied:
                        o2 = outcome(("external_fix", v))
                        ph[v] += 2 + 4 * o2
                        z[v] ^= o2
                else:
                    o = outcome(("merge", i))
                    ph[v] += 4 * o + (2 if m.get("s_source") is not None else 0)
                    z[v] ^= o
                for c in m["contacts"]:
                    if c["effect"] == "consume":
                        consumed.add(c["patch"])
                        o = outcome(("patch", c["patch"]))
                        u = spider_of[c["patch"]]
                        ph[u] += 4 * o
                        z[u] ^= o
            for c in by_step_c[step]:
                v = c["spider"]
                # S spiders: at close for non-outputs; outputs at the end of the run.
                if d.needs_s(v) and x[v] and not d.is_output[v]:
                    z[v] ^= True
                h = c.get("patch")
                if h is not None and h not in consumed:
                    o = outcome(("holder", v))
                    ph[v] += 4 * o
                    z[v] ^= o
                if not d.is_output[v] and z[v]:
                    for w in d.corr[v]:
                        x[w] ^= True
                    for u in d.odd[v]:
                        if u != v:
                            z[u] ^= True
        for v in range(n):
            if d.is_output[v] and d.needs_s(v) and x[v]:
                z[v] ^= True
        corrections = {}
        for q, (v, had) in enumerate(d.outputs):
            corrections[q] = (z[v], x[v]) if had else (x[v], z[v])
        return ph, corrections, fixes

    def sample(self, rb: dict, U, samples: int, seed: int) -> None:
        import numpy as np

        X = np.array([[0, 1], [1, 0]])
        Z = np.diag([1, -1])
        rng = random.Random(seed)
        for k in range(samples):
            drawn: dict[tuple, bool] = {}

            def outcome(key, drawn=drawn):
                drawn[key] = rng.random() < 0.5
                return drawn[key]

            ph, corr, _ = self.frame(outcome)
            M = self._graph(rb, ph).to_matrix()
            Pm = np.eye(1)
            for q in range(len(self.d.outputs)):
                xx, zz = corr[q]
                Pm = np.kron(Pm, np.linalg.matrix_power(X, int(xx)) @ np.linalg.matrix_power(Z, int(zz)))
            if not _proportional(np, Pm @ M, U):
                minus = sorted(k_ for k_, o in drawn.items() if o)
                self.at = {"step": self.steps}
                self.bad("Sampling", f"sample {k}: the corrected output is wrong (outcomes -1 at {minus[:6]}{'...' if len(minus) > 6 else ''})")
                return

    # ------------------------------------------------------------ all
    def run(self, samples: int = 8, seed: int = 0, max_qubits: int = 8, max_spiders: int = 60) -> list[Finding]:
        if not self.load():
            return self.out
        self.replay()
        if not self.ok_patches:
            return self.out
        rb = self.rebuild()
        small = len(self.d.outputs) <= max_qubits and len(self.d.inputs) <= max_qubits and self.d.n <= max_spiders
        if rb is not None and small and not self.out:
            U = self.circuit_matrix()
            if U is not None:
                self.matrix(rb, U)
                if not self.out and samples > 0:
                    self.sample(rb, U, samples, seed)
        return self.out


def _proportional(np, M, U) -> bool:
    if M.shape != U.shape:
        return False
    i = np.unravel_index(np.argmax(abs(U)), U.shape)
    if abs(M[i]) < 1e-12:
        return False
    c = M[i] / U[i]
    return bool(np.allclose(M, c * U, atol=1e-8 * max(1.0, abs(c))))


def check(schedule: dict[str, Any], samples: int = 8, seed: int = 0) -> list[Finding]:
    """All findings for a schedule (empty if it is correct)."""
    return Checker(json.loads(json.dumps(schedule))).run(samples=samples, seed=seed)


def viz_page(runs: list[tuple[str, dict, list[Finding]]], template: str | Path | None = None) -> str:
    """A viewer page (the Rust tool's `viz/viz.html`) for these runs."""
    path = Path(template) if template else Path(__file__).resolve().parents[2] / "crates/lattice-core/viz/viz.html"
    html = path.read_text()
    data = {"format": "lattice-viz", "version": 1, "runs": [{"name": n, "schedule": s, "findings": f} for n, s, f in runs]}
    placeholder = '<script id="lattice-data" type="application/json">null</script>'
    if placeholder not in html:
        raise ValueError("viewer template has no data placeholder")
    text = json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
    return html.replace(placeholder, f'<script id="lattice-data" type="application/json">{text}</script>')


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="lattice-check", description="Check lattice-surgery schedules (M5).")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--samples", type=int, default=8, help="outcome samples per schedule (0 to skip)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", action="store_true", help="print the findings as JSON")
    ap.add_argument("--viz", help="write a viewer page for the (first two) schedules with these findings")
    a = ap.parse_args(argv)
    ok = True
    runs = []
    for f in a.files:
        s = json.loads(Path(f).read_text())
        out = check(s, samples=a.samples, seed=a.seed)
        runs.append((f, s, out))
        ok &= not out
        if a.json:
            print(json.dumps({"file": f, "findings": out}))
        elif out:
            for x in out:
                print(f"{f}: {x['rule']}: {x['message']}")
        else:
            print(f"{f}: ok")
    if a.viz:
        Path(a.viz).write_text(viz_page(runs[:2]))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
