"""``weave``, the Lattice Weave command line.

    weave place DIAGRAM [--board FILE] [--order all|greedy|frontier|index|shuffled-N]
                [--model BOARD.pt] [--order-model ORDER.pt]
                [--given 3,0,1,...] [-o SCHEDULE] [--lli FILE] [--viz PAGE] [--check]
    weave viz SCHEDULE [SCHEDULE] -o PAGE
    weave board check FILE...
    weave board show FILE
    weave serve [--port 8765] [--open] [--model board.pt] [--order-model order.pt]
    weave bench [--set fixtures|scale|all] [-o RESULTS]

Without ``--board`` the board search picks the board (its size, patterns,
T factories) by packing; S states are made on free lane cells as needed. The output is the schedule
(``lattice-schedule`` version 5): the volume and its instructions.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from . import core
from .pages import layers_page


def _read(path: str) -> str:
    return Path(path).read_text()


def _write(path: str, text: str) -> None:
    Path(path).write_text(text)


def _t_count(x: str) -> int | str:
    if x == "auto":
        return x
    try:
        return int(x)
    except ValueError:
        raise argparse.ArgumentTypeError(f"a number or auto, not {x!r}") from None


def _search_options(a: argparse.Namespace) -> dict:
    o = {"t_factories": a.t_factories, "period": a.period,
         "finalists": a.finalists, "threads": a.threads}
    if a.max_width:
        o["max_width"] = a.max_width
    if a.max_height:
        o["max_height"] = a.max_height
    if getattr(a, "route_costs", None):
        from .route_model.costs import load
        o["route_costs"] = load(a.route_costs)
    return o


def cmd_place(a: argparse.Namespace) -> int:
    diagram = _read(a.diagram)
    order = [int(x) for x in a.given.split(",")] if a.given else a.order
    picker = policy = None
    if a.model:
        from .board_model.picker import ModelPicker
        picker = ModelPicker(a.model)
    if a.order_model:
        from .order_model.order import load_policy
        policy = load_policy(a.order_model, samples=a.samples)
    t0 = time.time()
    board = json.loads(_read(a.board)) if a.board else None
    opts = _search_options(a) if board is None else {**_route_options(a), "period": a.period}
    if a.safe:
        safe = {k: opts[k] for k in ("t_factories", "period", "threads", "route_costs") if k in opts}
        r = core.safe_compile(diagram, **safe)
    else:
        r = core.compile(diagram, board, order, picker=picker, policy=policy, **opts)
    board, sch, summary = r["board"], r["schedule"], r.get("summary")
    secs = time.time() - t0
    if a.output:
        _write(a.output, json.dumps(sch) + "\n")
    if a.lli:
        _write(a.lli, "\n".join(sch["instructions"]) + "\n")
    if a.board_out:
        _write(a.board_out, json.dumps(board) + "\n")
    if a.viz:
        _write(a.viz, layers_page([(Path(a.diagram).name, sch)]))
    findings, replay = None, None
    if a.check:
        from .schedule_replay import check
        from .volume_check import check_volume
        findings = [f"{x['rule']}: {x['message']}" for x in check_volume(sch)]
        replay = check(sch)
    if a.json:
        print(json.dumps({"steps": sch["steps"], "volume": sch["volume"], "width": board["width"],
                          "height": board["height"], "order": sch["order"], "operations": sch["operations"],
                          "seconds": secs, "orders": sch["orders"], "search": summary,
                          "findings": findings, "replay": replay}))
        return 0 if not findings and (replay is None or replay[0] in ("equal", "too large", "no circuit")) else 1
    label = summary["label"] if summary else f"{board['width']}x{board['height']} board"
    print(f"{a.diagram}: {sch['steps']} steps x ({board['width']}x{board['height']} board + {len(board['t_ports'])} T factories x 15) = volume {sch['volume']} "
          f"({sch['order']} order; {label}; {sch['operations']} operations; {secs:.1f} s)")
    if a.candidates and summary:
        for c in summary["candidates"]:
            mark = "*" if c["index"] == summary["best"] else " "
            got = f"{c['steps']} steps, volume {c['volume']} ({c['order']})" if c["finalist"] else \
                f"screen {c['screen_steps']} steps, volume {c['screen_volume']}"
            print(f" {mark} {c['cols']}/{c['rows']} {c['c']}x{c['r']} T{c['t_factories']} "
                  f"({c['width']}x{c['height']}): {got}")
    if findings is not None:
        print(f"  checker: {len(findings)} findings" + (f" (first: {findings[0]})" if findings else ""))
        print(f"  replay: {replay[1]}")
        if findings or replay[0] == "differs":
            return 1
    return 0


def cmd_viz(a: argparse.Namespace) -> int:
    runs = [(Path(f).name, json.loads(_read(f))) for f in a.files]
    for name, s in runs:
        if s.get("format") != "lattice-schedule":
            print(f"{name}: not a lattice-schedule file", file=sys.stderr)
            return 2
    _write(a.output, layers_page(runs[:2]))
    print(f"wrote {a.output}")
    return 0


def cmd_board(a: argparse.Namespace) -> int:
    bad = 0
    for f in a.files if a.what == "check" else a.files[:1]:
        text = _read(f)
        try:
            problems = core.board_check(text)
        except ValueError as e:
            problems = [str(e)]
        if a.what == "show" and not problems:
            print(core.board_render(text), end="")
        for p in problems:
            print(f"{f}: {p}")
        if a.what == "check" and not problems:
            print(f"{f}: ok")
        bad += bool(problems)
    return 1 if bad else 0


def cmd_serve(a: argparse.Namespace) -> int:
    from .serve import serve
    serve(a.port, a.examples, a.open, a.model, a.order_model, a.route_costs, a.step_weights, a.models)
    return 0


def _route_options(a: argparse.Namespace) -> dict:
    """The router options of ``place``: learned costs, if any."""
    o = _search_options(a)
    return {k: o[k] for k in ("route_costs",) if k in o}


def cmd_bench(a: argparse.Namespace) -> int:
    from .bench import main as bench_main
    return bench_main(a)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="weave", description="Lattice Weave: a lattice-surgery spider compiler")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("place", help="pack a diagram's spiders into spacetime and write its schedule")
    p.add_argument("diagram")
    p.add_argument("--board", help="place on this board instead of searching")
    p.add_argument("--order", default="all", help="all (the portfolio), greedy, frontier, index or shuffled-N")
    p.add_argument("--given", help="a spider priority list, comma-separated (overrides --order)")
    p.add_argument("--safe", action="store_true",
                   help="the pass that always finishes: one fixed order on boards sized to its width")
    p.add_argument("--model", help="a trained board model: the search starts from its boards "
                                   "(and, with --t-factories auto, it picks the count)")
    p.add_argument("--order-model", help="a trained order model or step network (weave-order-train, "
                   "weave-step-train): pack with its orders (overrides --order)")
    p.add_argument("--samples", type=int, default=8, help="orders drawn from --order-model besides its best")
    p.add_argument("--period", type=int, default=10, help="steps a T factory takes per state (default 10)")
    p.add_argument("--t-factories", type=_t_count, default="auto", metavar="N|auto",
                   help="T factories, their ports on the board's edge (default auto: the search "
                        "tries several counts and keeps the smallest volume)")
    p.add_argument("--max-width", type=int)
    p.add_argument("--max-height", type=int)
    p.add_argument("--finalists", type=int, default=3, help="boards packed with every order")
    p.add_argument("--threads", type=int, default=0, help="0: one per core")
    p.add_argument("--route-costs", metavar="FILE",
                   help="weighted routing with learned cell costs (a weave-route-tune file)")
    p.add_argument("-o", "--output", help="write the schedule (JSON) here")
    p.add_argument("--lli", help="write the instruction list (text) here")
    p.add_argument("--board-out", help="write the board here")
    p.add_argument("--viz", help="write a viewer page here")
    p.add_argument("--check", action="store_true", help="run the volume checker and the replay")
    p.add_argument("--candidates", action="store_true", help="print the search's boards")
    p.add_argument("--json", action="store_true", help="print a JSON summary")
    p.set_defaults(fn=cmd_place)

    p = sub.add_parser("viz", help="write a self-contained viewer page for schedules")
    p.add_argument("files", nargs="+")
    p.add_argument("-o", "--output", default="view.html")
    p.set_defaults(fn=cmd_viz)

    p = sub.add_parser("board", help="check or show board files")
    p.add_argument("what", choices=["check", "show"])
    p.add_argument("files", nargs="+")
    p.set_defaults(fn=cmd_board)

    p = sub.add_parser("serve", help="the GUI in the browser (http://127.0.0.1:PORT/)")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--examples", help="directory of example diagrams (default: the repository's fixtures)")
    p.add_argument("--open", action="store_true", help="open the page in the default browser")
    p.add_argument("--models", metavar="DIR",
                   help="folder whose board, order, step and route folders hold the model "
                   "files the page lists (default: the repository's models)")
    p.add_argument("--model", metavar="FILE", help="the board model selected at the start: a path, or a "
                   "file name in the models folder's board folder (default: board-cost.pt)")
    p.add_argument("--order-model", metavar="FILE", help="the same for the learned order (default: order.pt)")
    p.add_argument("--step-weights", metavar="FILE",
                   help="the same for the step-by-step order's weights (default: step.json)")
    p.add_argument("--route-costs", metavar="FILE", help="the same for the router weights (default: route-big.json)")
    p.set_defaults(fn=cmd_serve)

    p = sub.add_parser("bench", help="place the benchmark diagrams, check them and report")
    p.add_argument("--set", default="fixtures", choices=["fixtures", "scale", "all"])
    p.add_argument("--only", help="only diagrams whose name contains this")
    p.add_argument("--no-check", action="store_true", help="skip the checker and the replay")
    p.add_argument("--route-costs", metavar="FILE", help="learned router costs (as for place)")
    p.add_argument("-o", "--output", help="write the results (JSON) here")
    p.set_defaults(fn=cmd_bench)

    a = ap.parse_args(argv)
    try:
        return a.fn(a)
    except (ValueError, OSError) as e:
        print(f"weave: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
