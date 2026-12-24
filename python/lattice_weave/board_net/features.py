"""What the board network reads (numpy, no PyTorch).

The order is fixed before the board, so the network sees it: how many
spiders are open at each placement, when T states are needed and how long
each spider stays open. A board's numbers include how it fits that order:
slots against the slots needed, and its T ports."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .. import core
from ..board_model import features as circuit
from ..board_model import spiders

Json = dict[str, Any]

POINTS = 24
"""Points each curve over the order is resampled to."""

ORDER_FEATURES = ["place", "open_for", "open_now", "placed_neighbours", "closes"]
NODE_FEATURES = spiders.SPIDER_FEATURES + ORDER_FEATURES
CIRCUIT_FEATURES = (circuit.DIAGRAM_FEATURES + ["width", "need"]
                    + [f"{c}_{i}" for c in ("open", "t", "wires") for i in range(POINTS)])
BOARD_FEATURES = ["cols_paired", "rows_paired", "c", "r", "width", "height", "area", "slots", "t_factories",
                  "period", "shape", "slots_per_need", "spare_slots", "t_steps", "spiders_per_slot",
                  "factory_share"]
"""``t_factories`` is the number of T ports. It, ``period`` (now always 1) and
``factory_share`` keep the names and formulas they had when boards could have
T factories, so that networks trained then still work."""
LISTS = {"node": NODE_FEATURES, "circuit": CIRCUIT_FEATURES, "board": BOARD_FEATURES}


class Circuit:
    """What every order of a circuit shares: read once."""

    def __init__(self, d: Json):
        n = len(d["spiders"])
        self.d = d
        g = spiders.graph(d)
        self.x = np.asarray(g.x)
        wires = np.asarray(g.wires, np.int64).reshape(-1, 2)
        self.wires = np.concatenate([wires, wires[:, ::-1]]).T
        self.flow = np.asarray(g.flow, np.int64).reshape(-1, 2).T
        f = circuit.diagram_features(d)
        self.side = [math.log1p(float(f[k])) for k in circuit.DIAGRAM_FEATURES]
        self.nb: list[list[int]] = [[] for _ in range(n)]
        for w in d["wires"]:
            self.nb[w["a"]].append(w["b"])
            self.nb[w["b"]].append(w["a"])
        self._links: dict[str, np.ndarray] | None = None

    def links(self) -> dict[str, np.ndarray]:
        """For the numpy network: the matrices that average each spider's
        neighbours along the wires and the flow both ways."""
        if self._links is None:
            def mean(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
                n = len(self.x)
                a = np.bincount(dst * n + src, minlength=n * n).reshape(n, n).astype(np.float32)
                return a / np.maximum(a.sum(1, keepdims=True), 1)
            self._links = {"wire": mean(*self.wires), "pred": mean(*self.flow), "succ": mean(*self.flow[::-1])}
        return self._links


def open_until(d: Json, seq: list[int], flow: np.ndarray | None = None) -> tuple[list[int], list[int]]:
    """For each spider, the placement it opens at and the one it can close
    after (``n`` for an output), as ``guarantee.rs`` works out the width."""
    n = len(d["spiders"])
    pos = [0] * n
    for i, v in enumerate(seq):
        pos[v] = i
    outs = {b["spider"] for b in d["outputs"]}
    end = list(pos)
    for w in d["wires"]:
        a, b = w["a"], w["b"]
        end[a] = max(end[a], pos[b])
        end[b] = max(end[b], pos[a])
    for v in outs:
        end[v] = n
    s, t = (Circuit(d).flow if flow is None else flow)
    e = np.array(end)
    out = np.zeros(n, bool)
    out[list(outs)] = True
    s, t = s[~out[t]], t[~out[t]]
    while True:
        new = e.copy()
        np.maximum.at(new, t, e[s])
        if (new == e).all():
            return pos, e.tolist()
        e = new


def _curve(values: np.ndarray) -> np.ndarray:
    return np.interp(np.linspace(0, len(values) - 1, POINTS), np.arange(len(values)), values)


@dataclass
class Case:
    """One circuit with one spider order, as arrays."""

    x: np.ndarray        # per spider: NODE_FEATURES
    wires: np.ndarray    # (2, m), both ways
    flow: np.ndarray     # (2, m), earlier to later
    seq: np.ndarray      # the spiders in the order
    side: np.ndarray     # CIRCUIT_FEATURES
    need: int
    n_t: int
    circuit: Circuit


def case(d: Json, order: list[int], shared: Circuit | None = None) -> Case:
    """``shared``: the circuit's own part, if already read."""
    shared = shared or Circuit(d)
    n = len(d["spiders"])
    ins = sorted({b["spider"] for b in d["inputs"]})
    seen: set[int] = set()
    seq = [v for v in [*ins, *order, *range(n)] if not (v in seen or seen.add(v))]
    pos, end = open_until(d, seq, shared.flow)
    step = np.zeros(n + 1)
    for v in range(n):
        step[pos[v]] += 1
        step[min(n, max(end[v], pos[v] + 1))] -= 1
    now = np.cumsum(step[:n])
    width = int(now.max())
    need = width + core.SAFE_SPARE
    nb = shared.nb
    placed = [sum(pos[u] < pos[v] for u in nb[v]) for v in range(n)]
    closes = [0] * n
    for v in range(n):
        if end[v] < n:
            closes[seq[end[v]]] += 1
    extra = [[pos[v] / max(1, n - 1), (end[v] - pos[v]) / n, now[pos[v]] / width,
              placed[v] / max(1, len(nb[v])), math.log1p(closes[v])] for v in range(n)]
    x = np.concatenate([shared.x, extra], 1)
    is_t = np.array([d["spiders"][v]["k"] % 2 for v in seq], float)
    side = np.concatenate([
        shared.side, np.log1p([width, need]),
        _curve(now / width), _curve(np.cumsum(is_t) / max(1.0, is_t.sum())),
        _curve(np.log1p([placed[v] for v in seq]))])
    return Case(x.astype(np.float32), shared.wires, shared.flow, np.asarray(seq, np.int64),
                side.astype(np.float32), need, int(is_t.sum()), shared)


def boards(c: Case, keys: list[Json]) -> tuple[np.ndarray, np.ndarray]:
    """Each board's ``BOARD_FEATURES``, and the log of its tiles times the
    circuit's spiders. The network predicts the log volume on top of that
    second part, so it only has to learn how many steps a board takes per
    spider."""
    k = np.array([[b["cols"] == "paired", b["rows"] == "paired", b["c"], b["r"], b["width"], b["height"],
                   b["t_ports"]] for b in keys], float).reshape(-1, 7)
    slots, area, nt = k[:, 2] * k[:, 3], k[:, 4] * k[:, 5], k[:, 6]
    f = np.stack([k[:, 0], k[:, 1], np.log(k[:, 2]), np.log(k[:, 3]), np.log(k[:, 4]), np.log(k[:, 5]),
                  np.log(area), np.log(slots), np.log1p(nt), np.full(len(k), math.log1p(1)),
                  np.abs(np.log(k[:, 4] / k[:, 5])), slots / c.need, np.log1p(np.maximum(0, slots - c.need)),
                  np.log1p(c.n_t / np.maximum(1, nt)), np.log(len(c.x) / slots),
                  15 * nt / (area + 15 * nt)], 1)
    return f.astype(np.float32), (np.log(area) + math.log(len(c.x))).astype(np.float32)
