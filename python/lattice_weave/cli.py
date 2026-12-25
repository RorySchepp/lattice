"""``weave``, the Lattice Weave command line.

    weave place DIAGRAM [-o SCHEDULE] [--viz PAGE] [--check]
                [--order greedy|greedy-random] [--seed N]
    weave viz SCHEDULE [SCHEDULE] -o PAGE
    weave serve [--port 8765] [--open]
    weave bench [--set fixtures|scale|all] [-o RESULTS]

``weave place`` compiles in one go (``single.compile_safe``): one
order, one board, one pack. The output is the schedule (``lattice-schedule``
version 6): the volume and its instructions.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from . import models, single
from .pages import layers_page


def _read(path: str) -> str:
    return Path(path).read_text()


def _write(path: str, text: str) -> None:
    Path(path).write_text(text)


def compile_file(diagram: str, a: argparse.Namespace) -> dict:
    """Compile a diagram (JSON text) with the options of ``_compile_options``."""
    path = models.default(a.model)
    if not path:
        raise ValueError("no board network file: give one with --model")
    return single.compile_safe(diagram, single.load_scorer(path), order=a.order, seed=a.seed)


def check_schedule(sch: dict) -> tuple[list[str], tuple[str, str]]:
    """The findings of the volume checker and the outcome checker, and
    ``verify.check``'s ``(status, message)``: is it the circuit?"""
    from .outcome_check import check_outcomes
    from .verify import check
    from .volume_check import check_volume
    return [f"{x['rule']}: {x['message']}" for x in check_volume(sch) + check_outcomes(sch["instructions"])], check(sch)


def cmd_place(a: argparse.Namespace) -> int:
    t0 = time.time()
    r = compile_file(_read(a.diagram), a)
    board, sch, summary = r["board"], r["schedule"], r["summary"]
    secs = time.time() - t0
    if a.output:
        _write(a.output, json.dumps(sch) + "\n")
    if a.lli:
        _write(a.lli, "\n".join(sch["instructions"]) + "\n")
    if a.viz:
        _write(a.viz, layers_page([(Path(a.diagram).name, sch)]))
    findings, circuit = check_schedule(sch) if a.check else (None, None)
    bad = bool(findings) or (circuit is not None and circuit[0] == "differs")
    if a.json:
        print(json.dumps({"steps": sch["steps"], "volume": sch["volume"], "width": board["width"],
                          "height": board["height"], "operations": sch["operations"], "seconds": secs,
                          "summary": summary, "findings": findings, "circuit": circuit}))
        return int(bad)
    print(f"{a.diagram}: volume {sch['volume']}, {sch['steps']} steps "
          f"({summary['order']}; {summary['label']}; {sch['operations']} operations; {secs:.1f} s)")
    if findings is not None:
        print(f"  checker: {len(findings)} findings" + (f" (first: {findings[0]})" if findings else ""))
        print(f"  circuit: {circuit[0]}: {circuit[1]}")
    return int(bad)


def cmd_viz(a: argparse.Namespace) -> int:
    runs = [(Path(f).name, json.loads(_read(f))) for f in a.files]
    for name, s in runs:
        if s.get("format") != "lattice-schedule":
            print(f"{name}: not a lattice-schedule file", file=sys.stderr)
            return 2
    _write(a.output, layers_page(runs[:2]))
    print(f"wrote {a.output}")
    return 0


def cmd_serve(a: argparse.Namespace) -> int:
    from .serve import serve
    serve(a.port, a.examples, a.open, a.model, a.models, a.blender)
    return 0


def cmd_bench(a: argparse.Namespace) -> int:
    from .bench import main as bench_main
    return bench_main(a)


def _compile_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--order", default="greedy", choices=list(single.ORDERS), help="the spider order (default greedy)")
    p.add_argument("--seed", type=int, default=1, help="for --order greedy-random")
    p.add_argument("--model", metavar="FILE", help="board network (.npz; default: the one that comes with it)")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="weave", description="Lattice Weave: a lattice-surgery spider compiler")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("place", help="pack a diagram's spiders into spacetime and write its schedule")
    p.add_argument("diagram")
    _compile_options(p)
    p.add_argument("-o", "--output", help="write the schedule (JSON) here")
    p.add_argument("--lli", help="write the instruction list (text) here")
    p.add_argument("--viz", help="write a viewer page here")
    p.add_argument("--check", action="store_true", help="run the volume and outcome checkers and prove the schedule is its circuit")
    p.add_argument("--json", action="store_true", help="print a JSON summary")
    p.set_defaults(fn=cmd_place)

    p = sub.add_parser("viz", help="write a self-contained viewer page for schedules")
    p.add_argument("files", nargs="+")
    p.add_argument("-o", "--output", default="view.html")
    p.set_defaults(fn=cmd_viz)

    p = sub.add_parser("serve", help="the GUI in the browser (http://127.0.0.1:PORT/)")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--examples", help="directory of example diagrams (default: the repository's fixtures)")
    p.add_argument("--open", action="store_true", help="open the page in the default browser")
    p.add_argument("--models", metavar="DIR",
                   help="folder whose board folder holds the board network files (.npz) the page lists "
                   "(default: the ones that come with it)")
    p.add_argument("--model", metavar="FILE", help="the board network selected at the start: a path, or a "
                   "file name in the models folder's board folder (default: free-t.npz)")
    p.add_argument("--blender", metavar="PATH", help="the Blender program that renders the 3D view's pictures "
                   "(default: $BLENDER, or where it is usually installed)")
    p.set_defaults(fn=cmd_serve)

    p = sub.add_parser("bench", help="compile the benchmark diagrams, check them and report")
    p.add_argument("--set", default="fixtures", choices=["fixtures", "scale", "all"])
    p.add_argument("--only", help="only diagrams whose name contains this")
    p.add_argument("--no-check", action="store_true", help="skip the checks")
    _compile_options(p)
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
