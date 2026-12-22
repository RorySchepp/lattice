"""``weave-zx-net``: train and test the network that picks how far to
simplify a circuit's ZX diagram (``zx_net``).

    weave-zx-net run -o runs/zx-net              # everything
    weave-zx-net run -o runs/try-zx --quick      # a quick look, to see that it works

It packs every setting's diagram of each training circuit once, trains the
network to pick the setting that packs smallest, and tests it on circuits it
never saw. Only training tries all settings: a compile computes the picked
one alone.

``run`` can be stopped at any time and started again with the same command.
The output folder holds ``train.jsonl`` and ``test.jsonl`` (the packs),
``zx-net.npz`` (the network) and ``test.md`` (the result). Training needs
PyTorch: ``pip install -e '.[ml]'``."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from . import frontend, models, single, zx_net, zx_rewrite
from .board_net import circuits, data
from .board_net.evaluate import change, interval
from .board_net.run import _range
from .volume_check import check_volume

Json = dict[str, Any]
D = zx_rewrite.DEFAULT
MARGINS = (0.0, 0.0025, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 9.0)
say = lambda s: print(s, file=sys.stderr, flush=True)  # noqa: E731


# ------------------------------------------------------------------- data

def circuit(job: Json) -> Any:
    if job["kind"] == "random":
        return frontend.random_clifford_t(job["qubits"], job["gates"], job["seed"])
    return circuits.structured(job["kind"], job["qubits"], job["seed"])


def one(job: Json, o: Json) -> Json:
    """A circuit's diagram, and the volume of every setting."""
    c, scorer = circuit(job), data.scorer(o["picker"])

    def pack(d: Json) -> Json:
        return single.compile_safe(d, scorer, o["period"], instructions=False)["schedule"]

    g = zx_rewrite.start(c)
    done: dict[str, int] = {}  # settings often give the same diagram
    volumes, findings = [], 0
    for s in range(len(zx_rewrite.SETTINGS)):
        d = frontend.diagram_of(zx_rewrite.apply(g, s))
        if d is None:
            raise AssertionError("a setting lost the flow")
        key = json.dumps(d)
        if key not in done:
            if c.qubits <= 6 and not frontend.matches_circuit(d, c):
                raise AssertionError("a setting's diagram is not the circuit")
            sch = pack(d)
            done[key], findings = sch["volume"], findings + bool(check_volume(sch))
        volumes.append(done[key])
    r = {"name": job["name"], "round": 0, "volume": volumes, "findings": findings, "graph": zx_net.read(g).json()}
    if o["test"]:
        r["clifford"] = pack(frontend.circuit_to_diagram(c, "clifford"))["volume"]
    return r


class Item:
    def __init__(self, r: Json):
        self.name, self.g = r["name"], zx_net.Graph(**r["graph"])
        y = np.log(r["volume"])
        self.y = (y - y[D]).astype(np.float32)


# --------------------------------------------------------------- training

def network(hidden: int, layers: int) -> Any:
    """The network in PyTorch; ``zx_net.forward`` is the same in numpy."""
    import torch
    from torch import nn

    class Layer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.own, self.mean, self.sum = (nn.Linear(hidden, hidden) for _ in range(3))
            self.norm = nn.LayerNorm(hidden)

        def forward(self, h: Any, src: Any, dst: Any, count: Any) -> Any:
            near = torch.zeros_like(h).index_add_(0, dst, h[src])
            return h + torch.relu(self.norm(self.own(h) + self.mean(near / count) + self.sum(near / 8)))

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            for name, n in (("node", len(zx_net.NODE)), ("whole", len(zx_net.WHOLE))):
                self.register_buffer(f"{name}_mean", torch.zeros(n))
                self.register_buffer(f"{name}_std", torch.ones(n))
            self.inp = nn.Linear(len(zx_net.NODE), hidden)
            self.layers = nn.ModuleList(Layer() for _ in range(layers))
            self.out = nn.Sequential(nn.Linear(len(zx_net.WHOLE) + 2 * hidden, hidden), nn.ReLU(),
                                     nn.Linear(hidden, len(zx_rewrite.SETTINGS)))
            self.drop = nn.Dropout(0.1)

        def scale(self, name: str, x: np.ndarray) -> None:
            std = x.std(0)
            std[std < 1e-3] = 1
            getattr(self, f"{name}_mean").copy_(torch.from_numpy(x.mean(0)))
            getattr(self, f"{name}_std").copy_(torch.from_numpy(std))

        def forward(self, gs: list[zx_net.Graph]) -> Any:
            dev = self.node_mean.device
            put = lambda a: torch.from_numpy(a).to(dev)  # noqa: E731
            sizes = [len(g.x) for g in gs]
            off = np.cumsum([0] + sizes)
            src, dst = put(np.concatenate([g.wires + o for g, o in zip(gs, off)], 1))
            of = put(np.repeat(np.arange(len(gs)), sizes))
            h = torch.relu(self.inp((put(np.concatenate([g.x for g in gs])) - self.node_mean) / self.node_std))
            count = torch.zeros(len(h), device=dev).index_add_(0, dst, torch.ones(len(dst), device=dev))
            for layer in self.layers:
                h = layer(h, src, dst, count.clamp_min(1)[:, None])
            mean = torch.zeros(len(gs), h.shape[1], device=dev).index_add_(0, of, h) / put(np.array(sizes, np.float32))[:, None]
            top = torch.full_like(mean, -torch.inf).scatter_reduce_(0, of[:, None].expand_as(h), h, "amax")
            whole = (put(np.stack([g.whole for g in gs])) - self.whole_mean) / self.whole_std
            y = self.out(self.drop(torch.cat([whole, mean, top], 1)))
            return y - y[:, [D]]

        def weights(self) -> dict[str, np.ndarray]:
            return {k: v.detach().cpu().float().numpy().copy() for k, v in self.state_dict().items()}

    return Net()


def extra(y: np.ndarray, margin: float, item: Item) -> float:
    """How far above the best setting the pick is."""
    return math.expm1(float(item.y[zx_net.choose(y, margin)] - item.y.min()))


def fit(train: list[Item], val: list[Item], a: argparse.Namespace, seed: int, device: str) -> dict[str, np.ndarray]:
    import torch

    from .board_net.train import choice

    torch.manual_seed(seed)
    rng = random.Random(seed)
    m = network(a.hidden, a.layers)
    m.scale("node", np.concatenate([i.g.x for i in train]))
    m.scale("whole", np.stack([i.g.whole for i in train]))
    m.to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-2)
    steps = a.epochs * math.ceil(len(train) / a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps)
    best, kept, t0 = math.inf, m.weights(), time.time()
    for ep in range(1, a.epochs + 1):
        m.train()
        rng.shuffle(train)
        total = 0.0
        for i in range(0, len(train), a.batch):
            batch = train[i:i + a.batch]
            y = torch.from_numpy(np.stack([x.y for x in batch])).to(device)
            p = m([x.g for x in batch])
            x = choice(p, y, torch.ones_like(y, dtype=torch.bool))[0] + 5 * torch.nn.functional.huber_loss(p, y, delta=0.1)
            opt.zero_grad()
            x.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            sched.step()
            total += x.item() * len(batch)
        m.eval()
        with torch.no_grad():
            ys = np.concatenate([m([x.g for x in val[i:i + 64]]).cpu().numpy() for i in range(0, len(val), 64)])
        got = float(np.mean([extra(y, 0, x) for y, x in zip(ys, val)]))
        if got < best:
            best, kept = got, copy.deepcopy(m.weights())
        if ep % max(1, a.epochs // 10) == 0:
            left = (time.time() - t0) / ep * (a.epochs - ep)
            say(f"  network {seed - a.seed + 1}/{a.seeds}, epoch {ep}/{a.epochs}: loss {total / len(train):.3f}, picks "
                f"{100 * got:.2f}% above the best setting (kept {100 * best:.2f}%), about {left / 60:.0f} min left")
    return kept


def train(records: list[Json], path: Path, a: argparse.Namespace) -> None:
    import torch

    device = a.device if a.device != "auto" else "cuda" if torch.cuda.is_available() else "cpu"
    items = [Item(r) for r in records]
    val = [i for i in items if circuits.split(i.name) == "val"]
    tr = [i for i in items if circuits.split(i.name) != "val"]
    if not tr or not val:
        raise SystemExit("too few circuits: no training or no validation data")
    fixed = float(np.mean([extra(np.zeros(len(i.y)), 0, i) for i in val]))
    say(f"  {len(tr)} training and {len(val)} validation circuits, on {device}; "
        f"the default setting is {100 * fixed:.2f}% above the best")
    members = [fit(list(tr), val, a, a.seed + s, device) for s in range(a.seeds)]
    ys = [sum(zx_net.forward(w, a.layers, i.g) for w in members) / len(members) for i in val]
    cost = {m: float(np.mean([extra(y, m, i) for y, i in zip(ys, val)])) for m in MARGINS}
    margin = min(MARGINS, key=lambda m: (cost[m], -m))  # on a tie, closer to the default
    zx_net.save(path, a.layers, members, margin, {"circuits": len(items), "validation": cost[margin], "default": fixed})
    say("  another setting than the default is taken "
        + (f"when predicted {100 * margin:g}% smaller" if margin < 1 else "never: the network cannot tell yet"))


# -------------------------------------------------------------- the test

def report(rs: list[Json], net: zx_net.ZxNet, failed: int) -> tuple[str, bool]:
    for r in rs:
        v, y = r["volume"], net.predict(zx_net.Graph(**r["graph"]))
        r["volumes"] = {"net": v[zx_net.choose(y, net.margin)], "default": v[D], "best": min(v), "clifford": r["clifford"]}
        r["spiders"] = len(r["graph"]["x"])
    pct = lambda x: f"{100 * x:+.1f}%"  # noqa: E731
    sizes = (("under 60 spiders", 0, 60), ("60-249", 60, 250), ("250+", 250, 10**9))
    groups = [(n, q) for n, lo, hi in sizes if (q := [r for r in rs if lo <= r["spiders"] < hi])] + [("**all**", rs)]
    out = ["# ZX network test", "", f"{len(rs)} circuits it never trained on. Volume against the default setting "
           f"({zx_rewrite.describe(D)}); below zero is smaller.", "",
           "| | " + " | ".join(f"{n} ({len(q)})" for n, q in groups) + " |", "|---|" + "---:|" * len(groups)]
    for k, text in (("net", "**the network's pick**"), ("best", "the best setting every time"),
                    ("clifford", "PyZX's clifford level")):
        out.append(f"| {text} | " + " | ".join(pct(change(q, k, "default")) for _, q in groups) + " |")
    lo, hi = interval(rs, "net", "default")
    x = [r["volumes"]["net"] - r["volumes"]["default"] for r in rs]
    findings = sum(r["findings"] for r in rs)
    ok = hi < 0 and not findings and not failed
    out += ["", f"The network: {pct(change(rs, 'net', 'default'))} ({pct(lo)} to {pct(hi)}); smaller on "
            f"{sum(v < 0 for v in x)} circuits, the same on {sum(v == 0 for v in x)}, larger on {sum(v > 0 for v in x)}. "
            f"Packs with problems: {findings}. Circuits that failed: {failed}.", "",
            "**PASS**: use this network." if ok else "**NOT YET**: keep the default setting."]
    return "\n".join(out) + "\n", ok


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="weave-zx-net", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    run = ap.add_subparsers(dest="what", required=True).add_parser("run", help="packs, training and test")
    run.add_argument("-o", "--out", type=Path, required=True, help="output folder")
    run.add_argument("--quick", action="store_true", help="a small run, to see that everything works")
    run.add_argument("--circuits", type=int, default=5000, help="training and validation circuits (default 5000)")
    run.add_argument("--test-circuits", type=int, default=500)
    run.add_argument("--qubits", type=_range, default=(2, 24), help="default 2-24")
    run.add_argument("--gates", type=_range, default=(10, 800), help="random circuits' gates (default 10-800)")
    run.add_argument("--period", type=int, default=10, help="T factory period (default 10)")
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--picker", help="the board picker (default: the repository's)")
    run.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="packing processes (default: cores)")
    run.add_argument("--seeds", type=int, default=3, help="networks averaged (default 3)")
    run.add_argument("--epochs", type=int, default=60)
    run.add_argument("--batch", type=int, default=32)
    run.add_argument("--lr", type=float, default=2e-3)
    run.add_argument("--hidden", type=int, default=64)
    run.add_argument("--layers", type=int, default=4)
    run.add_argument("--device", default="auto", help="auto, cpu, cuda or mps")
    a = ap.parse_args(argv)
    try:
        import torch  # noqa: F401
    except ImportError:
        raise SystemExit("training needs PyTorch: pip install -e '.[ml]'") from None
    if a.quick:
        a.circuits, a.test_circuits, a.gates, a.qubits, a.epochs, a.seeds, a.hidden, a.layers = 40, 12, (10, 100), (2, 8), 5, 1, 16, 2
    a.picker = models.default(models.BOARD, a.picker)
    if not a.picker:
        raise SystemExit("no board picker file: give one with --picker")
    a.out.mkdir(parents=True, exist_ok=True)
    # Carrying on with other settings would mix two runs.
    config = json.loads(json.dumps({k: v for k, v in vars(a).items()
                                    if k not in ("what", "out", "workers", "device", "test_circuits")}))
    f = a.out / "config.json"
    if f.exists():
        old = json.loads(f.read_text())
        if diff := [k for k in config if old.get(k) != config[k]]:
            raise SystemExit(f"{a.out} holds a run with other settings ({', '.join(diff)}): use another folder")
    f.write_text(json.dumps(config, indent=1))

    def packs(name: str, count: int, test: bool) -> tuple[list[Json], int]:
        jobs = circuits.plan(count, a.seed, test, qubits=a.qubits, gates=a.gates)
        o = {"picker": a.picker, "period": a.period, "test": test}
        data.extend(a.out / name, one, jobs, o, a.workers, "testing" if test else "packing")
        want = {j["name"] for j in jobs}
        rs = [r for r in data.read(a.out / name) if r["name"] in want]
        return sorted((r for r in rs if "error" not in r), key=lambda r: r["name"]), sum("error" in r for r in rs)

    model = a.out / "zx-net.npz"
    say(f"Packing {a.circuits} circuits with every setting")
    records, _ = packs("train.jsonl", a.circuits, False)
    if not model.exists():
        say("Training")
        train(records, model, a)
    say(f"Testing on {a.test_circuits} new circuits")
    tested, failed = packs("test.jsonl", a.test_circuits, True)
    if not tested:
        raise SystemExit("no test circuit packed")
    text, ok = report(tested, zx_net.ZxNet(model), failed)
    (a.out / "test.md").write_text(text)
    print(text)
    if ok:
        folder = models.FOLDER / "zx"
        say(f"To use it: mkdir -p {folder} && cp {model} {folder}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
