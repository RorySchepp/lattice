"""``weave-board-net``: make the data, train and test the board network.

    weave-board-net run -o runs/board-net             # everything
    weave-board-net run -o runs/try --quick           # a few minutes, to see that it works
    weave-board-net test runs/board-net/board-net.npz # the test alone, on any network

``run`` can be stopped at any time and started again with the same command:
it carries on where it was. It leaves in the output folder ``data.jsonl``
(every pack), ``round-N.npz`` (the network after each round),
``board-net.npz`` (the final one) and ``test.md`` (the result)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from .. import models

Json = dict[str, Any]
QUICK = {"circuits": 60, "test_circuits": 12, "rounds": 1, "seeds": 1, "epochs": 4, "boards": 12, "top": 4,
         "gates": (10, 150), "qubits": (2, 10), "hidden": 32, "layers": 2}


def _range(text: str) -> tuple[int, int]:
    lo, _, hi = text.partition("-")
    r = int(lo), int(hi or lo)
    if not 0 < r[0] <= r[1]:
        raise argparse.ArgumentTypeError(f"not a range: {text}")
    return r


def _file(path: str) -> str:
    """A model file, or "" for "none" or a default that is not there."""
    if path in ("", "none"):
        return ""
    if not Path(path).exists():
        raise SystemExit(f"no such file: {path}")
    return str(Path(path).resolve())


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="weave-board-net", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    run = sub.add_parser("run", help="data, training and test")
    test = sub.add_parser("test", help="the test alone")
    test.add_argument("model", help="the network (.npz)")
    for p in (run, test):
        p.add_argument("-o", "--out", type=Path, required=p is run, help="output folder")
        p.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="packing processes (default: cores)")
        p.add_argument("--test-circuits", type=int, default=300)
        p.add_argument("--qubits", type=_range, default=(2, 32), help="default 2-32")
        p.add_argument("--gates", type=_range, default=(10, 1200), help="random circuits' gates (default 10-1200)")
        p.add_argument("--period", type=int, help="T factory period (default 10; 1 with --free-t)")
        p.add_argument("--free-t", action="store_true",
                       help="T states are free: a volume leaves the factories out, as other compilers count it")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--picker", default=models.default() or "none",
                       help="the picker to start from and beat (or none)")
    run.add_argument("--quick", action="store_true", help="a tiny run, to see that everything works")
    run.add_argument("--circuits", type=int, default=3000, help="training and validation circuits (default 3000)")
    run.add_argument("--boards", type=int, default=24, help="boards packed per circuit at first (default 24)")
    run.add_argument("--rounds", type=int, default=2, help="rounds of packing the network's own favourites")
    run.add_argument("--top", type=int, default=8, help="favourites packed per round")
    run.add_argument("--seeds", type=int, default=3, help="networks averaged in the final one (default 3)")
    run.add_argument("--epochs", type=int, default=30)
    run.add_argument("--batch", type=int, default=16, help="circuits per training step (default 16)")
    run.add_argument("--lr", type=float, default=1e-3)
    run.add_argument("--hidden", type=int, default=96)
    run.add_argument("--layers", type=int, default=4)
    run.add_argument("--device", default="auto", help="auto, cpu, cuda or mps (default: a CUDA GPU if there is one)")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = parser()
    a = ap.parse_args(argv)
    a.period = a.period or (1 if a.free_t else 10)
    first = _file(a.picker)
    say = lambda s: print(s, file=sys.stderr, flush=True)  # noqa: E731
    from . import circuits, data, evaluate

    if a.what == "test":
        out = a.out or Path(a.model).resolve().parent
        out.mkdir(parents=True, exist_ok=True)
        o = {"first": first, "model": _file(a.model), "period": a.period, "free_t": a.free_t}
        ok = evaluate.evaluate(out, o, a.test_circuits, a.seed, a.workers, {"qubits": a.qubits, "gates": a.gates})
        return 0 if ok else 1

    try:
        import torch  # noqa: F401
    except ImportError:
        raise SystemExit("training needs PyTorch: pip install -e '.[ml]'") from None
    from . import train

    if a.quick:
        for k, v in QUICK.items():
            setattr(a, k, v)
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    # Carrying on with other settings would mix two runs.
    config = json.loads(json.dumps({k: v for k, v in vars(a).items()
                                    if k not in ("what", "out", "workers", "device", "test_circuits")}))
    config["packer"] = "lane starts, shortest routes, columns step aside"  # a run from before these rules does not carry on
    if a.free_t:
        config["rules"] = "every edge lane tile a port, S fixes off the board"
    f = out / "config.json"
    if f.exists():
        old = json.loads(f.read_text())
        if diff := [k for k in config if old.get(k) != config[k]]:
            raise SystemExit(f"{out} holds a run with other settings ({', '.join(diff)}): use another folder")
    f.write_text(json.dumps(config, indent=1))

    plan = {"qubits": a.qubits, "gates": a.gates}
    o = {"first": first, "period": a.period, "free_t": a.free_t, "boards": a.boards, "top": a.top}
    path = out / "data.jsonl"
    final = out / "board-net.npz"
    if not final.exists():
        say(f"Round 0: packing {a.circuits} circuits")
        data.extend(path, data.start, circuits.plan(a.circuits, a.seed, False, **plan), o, a.workers, "packing")
        for r in range(1, a.rounds + 1):
            model = out / f"round-{r - 1}.npz"
            if not model.exists():
                say(f"Training on round {r - 1}'s packs")
                train.train(data.merged([x for x in data.read(path) if x["round"] < r]), model, a, 1)
            say(f"Round {r}: packing the network's favourites")
            data.extend(path, data.more, data.merged([x for x in data.read(path) if x["round"] < r]),
                        {**o, "round": r, "model": str(model.resolve())}, a.workers, "packing")
        say(f"Training the final network ({a.seeds} from different starts)")
        train.train(data.merged(data.read(path)), final, a, a.seeds)
    say(f"Testing on {a.test_circuits} new circuits")
    ok = evaluate.evaluate(out, {**o, "model": str(final.resolve())}, a.test_circuits, a.seed, a.workers, plan)
    say(f"The network is {final}, the result {out / 'test.md'}")
    if ok:
        say(f"To use it, copy it to {models.FOLDER / 'board'} and choose it in the GUI")
    return 0


if __name__ == "__main__":
    sys.exit(main())
