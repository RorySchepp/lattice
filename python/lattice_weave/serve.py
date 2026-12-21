"""The GUI server (``weave serve``): the page ``viz/app.html`` and a small
JSON API over the core, the front end, the checker and the replay, all in
this process. State (diagrams, runs) lives in memory."""

from __future__ import annotations

import json
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from . import core
from .pages import layers_page, page

REPO_MODELS = Path(__file__).resolve().parents[2] / "models"
REPO_FIXTURES = Path(__file__).resolve().parents[2] / "crates/lattice-weave/tests/fixtures/diagrams"


# The models folder has a folder per use, with its file types and the file
# selected by default.
MODEL_FOLDERS = {"board": (".pt", "board-cost.pt"), "order": (".pt", "order.pt"),
                 "step": (".json", "step.json"), "route": (".json", "route-big.json")}


class ApiError(Exception):
    pass


# The compile's steps, in order, as the page shows them.
STEPS = [("input", "Circuit"), ("zx", "ZX simplification"), ("flow", "Flow (gflow)"),
         ("boards", "Pick boards"), ("orders", "Pick spider orders"),
         ("pack", "Pack: next spider, place, route"), ("keep", "Keep the smallest"), ("check", "Check")]


class Job:
    """One compile run in the background (``start``): each step's state
    (pending, running, waiting, done, skipped or error) and detail, the live
    packing counts and, at the end, the run or the error."""

    def __init__(self, jid: int):
        self.id = jid
        self.steps = {k: {"key": k, "label": label, "state": "pending", "detail": ""} for k, label in STEPS}
        self.progress = core._core.Progress()
        self.live: str | None = None   # "search" or "pack" while the Rust core runs
        self.whole = False             # the search's finalists are the packing step
        self.orders_detail = ""
        self.run: dict | None = None
        self.diagram: dict | None = None
        self.board: dict | None = None
        self.error: str | None = None
        self.finished = False
        self.t0 = time.time()

    def set(self, key: str, state: str, detail: str | None = None) -> None:
        self.steps[key]["state"] = state
        if detail is not None:
            self.steps[key]["detail"] = detail

    def done(self, key: str, detail: str = "") -> None:
        """Step ``key`` is done; the next pending step is running."""
        self.set(key, "done", detail)
        keys = [k for k, _ in STEPS]
        for k in keys[keys.index(key) + 1:]:
            if self.steps[k]["state"] == "pending":
                self.set(k, "running")
            break

    def view(self) -> dict:
        """The steps as the page shows them now, live counts filled in."""
        steps = {k: dict(v) for k, v in self.steps.items()}
        snap = self.progress.snapshot()
        if self.live == "search":
            n = snap["searches"]
            pre = f"T factory try {n}: " if n > 1 else ""
            if snap["stage"] == 0:
                steps["boards"]["detail"] = f"{pre}{snap['done']} boards packed with the greedy order"
                if self.whole and n > 1:
                    steps["pack"].update(state="waiting", detail="waiting for the next factory count")
            else:
                steps["boards"]["detail"] = (f"{pre}{snap['screened']} boards packed with the greedy order; "
                                             "the best go on to every order")
                if self.whole:
                    steps["orders"].update(state="done", detail=self.orders_detail)
                    steps["pack"].update(state="running", detail=f"{pre}{snap['done']} of {snap['queued']} packs")
        elif self.live == "pack" and snap["queued"]:
            if steps["boards"]["state"] == "running":
                steps["boards"].update(state="done", detail="the model's best boards")
                steps["orders"].update(state="done", detail=self.orders_detail)
            steps["pack"].update(state="running", detail=f"{snap['done']} of {snap['queued']} packs")
        return {"job": self.id, "steps": [steps[k] for k, _ in STEPS], "finished": self.finished,
                "error": self.error, "run": self.run, "diagram": self.diagram, "board": self.board,
                "seconds": time.time() - self.t0}


class _NoJob(Job):
    """A job nobody watches (the plain ``run`` request)."""

    def __init__(self) -> None:
        super().__init__(-1)


class App:
    def __init__(self, fixtures: Path | None, model: str | None = None,
                 order_model: str | None = None, route_costs: str | None = None,
                 step_weights: str | None = None, models: str | Path | None = None):
        self.fixtures = fixtures
        self.models = Path(models).expanduser().resolve() if models else REPO_MODELS
        # The learned models' default paths: as given, or from the folder.
        files = self.model_files()
        self.model = self.default_model("board", model, files)
        self.order_model = self.default_model("order", order_model, files)
        self.route_costs = self.default_model("route", route_costs, files)
        self.step_default = self.default_model("step", step_weights, files)
        self.pickers: dict[tuple, Any] = {}
        self.lock = threading.Lock()
        self.diagrams: list[dict] = []   # {id, name, text, json}
        self.runs: list[dict] = []       # {id, name, file, check, replay, info}
        self.searched: dict[str, dict] = {}
        self.jobs: dict[int, Job] = {}

    # ------------------------------------------------------------ state
    @staticmethod
    def diagram_info(e: dict) -> dict:
        v = e["json"]
        src = v.get("source") or {}
        return {"id": e["id"], "name": e["name"], "level": v.get("level"), "stats": v.get("stats"),
                "source": {k: src.get(k) for k in ("name", "qubits", "gates", "t_count")},
                "spiders": len(v.get("spiders", [])), "inputs": len(v.get("inputs", [])),
                "outputs": len(v.get("outputs", []))}

    @staticmethod
    def run_info(r: dict) -> dict:
        f = r["file"]
        v = dict(r["info"], id=r["id"], name=r["name"])
        for k in ("steps", "volume", "cells_used", "splits", "order", "operations"):
            v[k] = f.get(k)
        v["width"], v["height"] = f["board"]["width"], f["board"]["height"]
        v["t_factories"] = len(f["board"]["t_ports"]) if f.get("version", 5) >= 5 else 0
        v["check"] = None if r["check"] is None else {"findings": len(r["check"]),
                                                      "first": r["check"][0] if r["check"] else None}
        v["replay"] = r["replay"]
        if r["info"].get("learned"):
            v["order"] = r["info"]["learned"]
        return v

    def model_files(self) -> dict[str, list[str]]:
        """The files in the models folder for each use, by name."""
        return {use: [str(p) for p in sorted((self.models / use).glob(f"*{ext}")) if p.is_file()]
                for use, (ext, _) in MODEL_FOLDERS.items()}

    def default_model(self, use: str, given: str | None, files: dict[str, list[str]]) -> str | None:
        """The path a use starts with: the one given (a path, or a file name
        in the use's folder), else the preferred file, else the first."""
        folder = self.models / use
        if given:
            p = Path(given).expanduser()
            if not p.is_file() and (folder / given).is_file():
                p = folder / given
            return str(p.resolve())
        preferred = str(folder / MODEL_FOLDERS[use][1])
        return preferred if preferred in files[use] else next(iter(files[use]), None)

    def state(self, a: dict) -> dict:
        names = sorted(p.stem for p in self.fixtures.glob("*.json")) if self.fixtures else []
        files = self.model_files()
        with self.lock:
            return {"model_files": files, "step_weights": self.step_default, "fixtures": names, "diagrams": [self.diagram_info(e) for e in self.diagrams],
                    "runs": [self.run_info(r) for r in self.runs], "model": self.model,
                    "order_model": self.order_model, "route_costs": self.route_costs}

    def add_diagram(self, name: str, text: str) -> dict:
        j = json.loads(text)
        if j.get("format") != "lattice-diagram":
            raise ApiError("not a lattice-diagram file")
        with self.lock:
            e = {"id": len(self.diagrams), "name": name, "text": text, "json": j}
            self.diagrams.append(e)
            return self.diagram_info(e)

    def get_diagram(self, a: dict) -> dict:
        with self.lock:
            try:
                return self.diagrams[int(a["diagram"])]
            except (KeyError, IndexError, ValueError, TypeError):
                raise ApiError("no such diagram") from None

    def add_run(self, name: str, file: dict, info: dict) -> dict:
        with self.lock:
            rid = max((r["id"] + 1 for r in self.runs), default=0)
            r = {"id": rid, "name": name, "file": file, "check": None, "replay": None, "info": info}
            self.runs.append(r)
            return self.run_info(r)

    def get_run(self, rid: int) -> dict:
        for r in self.runs:
            if r["id"] == rid:
                return r
        raise ApiError("no such run")

    # ------------------------------------------------------------ requests
    def fixture(self, a: dict) -> dict:
        name = str(a.get("name", ""))
        if not self.fixtures or "/" in name or ".." in name:
            raise ApiError("bad name")
        return self.add_diagram(name, (self.fixtures / f"{name}.json").read_text())

    def diagram(self, a: dict) -> dict:
        return self.add_diagram(a.get("name") or "uploaded", a["text"])

    def compile(self, a: dict, report: Any = None) -> dict:
        from . import frontend
        level = a.get("level", "fusion")
        if level not in ("fusion", "clifford"):
            raise ApiError("level is fusion or clifford")
        if a.get("random"):
            q, depth, seed = (int(x) for x in a["random"])
            name = f"random-{q}q-{depth}d-s{seed}"
            circ = frontend.random_clifford_t(q, depth, seed)
        else:
            name = a.get("name") or "circuit"
            try:
                circ = frontend.circuit_from_qasm(a["qasm"])
            except Exception as e:  # noqa: BLE001 - PyZX raises many kinds on bad QASM
                raise ApiError(f"cannot read the QASM: {e}") from None
        if report:
            report("input", f"{name}: {circ.qubits} qubits, {len(circ.gates)} gates")
        try:
            d = frontend.circuit_to_diagram(circ, level, name, report=report)
        except frontend.FrontendError as e:
            raise ApiError(f"front end failed: {e}") from None
        st = d["stats"]
        msg = f"{name}: {st['spiders']} spiders, {st['wires']} wires, {st['t_spiders']} T, level {d['level']}"
        fixed = sum(core.fixed_qubits(d))
        if fixed:
            msg += f", {fixed} fixed qubit{'s' if fixed != 1 else ''}"
        if d.get("fallback"):
            msg += f" ({d['fallback']})"
        if a.get("check_matrix") and circ.qubits <= 8 and not frontend.matches_circuit(d, circ):
            raise ApiError("front end: the diagram does not match the circuit's matrix")
        info = self.add_diagram(name, json.dumps(d))
        info["message"] = msg
        return info

    def _model(self, what: str, path: str, make: Any, arg: int) -> Any:
        """A learned model for a checkpoint, loaded once per file, version
        on disk and setting."""
        if not path:
            raise ApiError(f"no {what} given: enter its model file")
        p = Path(path).expanduser()
        if not p.is_file():
            raise ApiError(f"no {what} at {p}")
        key = (what, str(p.resolve()), p.stat().st_mtime, arg)
        with self.lock:
            if key in self.pickers:
                return self.pickers[key]
        try:
            m = make(p, arg)
        except ImportError as e:
            raise ApiError(f"the {what} needs PyTorch ({e}): pip install -e '.[ml]'") from None
        except Exception as e:  # noqa: BLE001 - a bad checkpoint is the user's to fix
            raise ApiError(f"cannot load the {what} {p}: {e}") from None
        with self.lock:
            self.pickers[key] = m
        return m

    def picker(self, path: str, top_k: int) -> Any:
        """The learned board picker for a checkpoint."""
        def make(p: Path, k: int) -> Any:
            from .board_model.picker import ModelPicker
            return ModelPicker(p, top_k=k)
        return self._model("board model", path, make, top_k)

    def orderer(self, path: str, samples: int) -> Any:
        """The learned placement order for a checkpoint: its most likely
        order and ``samples`` more drawn from it."""
        def make(p: Path, k: int) -> Any:
            from .order_model.order import load_policy
            return load_policy(p, samples=k)
        return self._model("order model", path, make, samples)

    def route(self, a: dict) -> dict:
        """The router options of a request: learned cell costs
        (``routing: "learned"``), or none (the default router weights)."""
        if a.get("routing", "shortest") != "learned":
            return {}
        from .route_model.costs import load
        p = Path(str(a.get("route_costs") or self.route_costs or "")).expanduser()
        if not p.is_file():
            raise ApiError(f"no router weights at {p}")
        try:
            return {"route_costs": load(p)}
        except (ValueError, KeyError, TypeError) as e:
            raise ApiError(f"cannot load the router weights {p}: {e}") from None

    def searched_board(self, a: dict, progress: Any = None) -> tuple[dict, float]:
        e = self.get_diagram(a)
        b = a.get("board") or {}
        route = self.route(a)
        key = json.dumps([e["id"], b, route], sort_keys=True)
        t_choices = [int(t) for t in b.get("t_choices") or [] if int(t) > 0] or None
        with self.lock:
            if key in self.searched:
                return self.searched[key], 0.0
        opts = {k: b[k] for k in ("t_factories", "period", "max_width", "max_height", "finalists", "threads")
                if k in b}
        if progress is not None:
            opts["progress"] = progress
        t0 = time.time()
        if b.get("kind") == "model":
            from .board_model.picker import pack_top, search_with
            k = max(1, int(b.get("top_k", 3)))
            picker = self.picker(str(b.get("model") or self.model or ""), k)
            if b.get("no_walk"):
                # Only the model's boards, each with every order.
                opts.pop("finalists", None)
                r = pack_top(e["json"], picker, k, t_choices=t_choices, **route, **opts)
            else:
                r = search_with(e["json"], picker, t_choices=t_choices, **route, **opts)
            with self.lock:
                self.searched[key] = r
            return r, time.time() - t0
        r = core.search(e["text"], **route, **opts)
        with self.lock:
            self.searched[key] = r
        return r, time.time() - t0

    @staticmethod
    def safe_order(a: dict) -> list[int] | None:
        """The safe pass's one order: the priority list if one is given,
        otherwise None (the greedy order, fixed from the graph)."""
        order = a.get("order")
        if isinstance(order, list):
            try:
                return [int(x) for x in order]
            except (TypeError, ValueError):
                raise ApiError("a priority list is spider ids, comma-separated") from None
        return None

    def safe_board(self, a: dict, progress: Any = None) -> tuple[dict, float]:
        """The safe pass (``core.safe_compile``, as ``weave place --safe``):
        one fixed order on boards sized to its width, each packed once."""
        e = self.get_diagram(a)
        b = a.get("board") or {}
        route = self.route(a)
        order = self.safe_order(a)
        opts = {k: b[k] for k in ("t_factories", "period", "threads") if k in b}
        key = json.dumps(["safe", e["id"], opts, order, route], sort_keys=True)
        with self.lock:
            if key in self.searched:
                return self.searched[key], 0.0
        t0 = time.time()
        try:
            r = core.safe_compile(e["json"], order=order, progress=progress, **route, **opts)
        except ValueError as err:
            raise ApiError(str(err)) from None
        with self.lock:
            self.searched[key] = r
        return r, time.time() - t0

    def fixed_board(self, a: dict) -> dict:
        e = self.get_diagram(a)
        b = a.get("board") or {}
        spec = {k: b[k] for k in ("cols", "rows", "c", "r", "t_factories", "period") if k in b}
        if spec.get("t_factories") == "auto":
            route = self.route(a)
            key = json.dumps(["fixed", e["id"], spec, route], sort_keys=True)
            with self.lock:
                if key in self.searched:
                    return self.searched[key]
            board = core.board_auto(e["text"], inputs=len(e["json"]["inputs"]),
                                    outputs=len(e["json"]["outputs"]), fixed=core.fixed_qubits(e["json"]),
                                    **route, **spec)
            with self.lock:
                self.searched[key] = board
            return board
        return core.board_family(inputs=len(e["json"]["inputs"]), outputs=len(e["json"]["outputs"]),
                                 fixed=core.fixed_qubits(e["json"]), **spec)

    @staticmethod
    def is_search(a: dict) -> bool:
        """The board search picks the board: from its own start boards
        (``search``) or from a learned picker's (``model``)."""
        return (a.get("board") or {}).get("kind", "search") in ("search", "model")

    @staticmethod
    def is_safe(a: dict) -> bool:
        """The safe pass picks the board and packs it (``kind: "safe"``)."""
        return (a.get("board") or {}).get("kind") == "safe"

    def board(self, a: dict) -> dict:
        extra: dict[str, Any] = {}
        if self.is_search(a):
            r, secs = self.searched_board(a)
            b = r["board"]
            extra = {"search": r["summary"], "label": r["summary"]["label"], "seconds": secs}
            if "picker" in r:
                extra["picker"] = r["picker"]
        elif self.is_safe(a):
            r, secs = self.safe_board(a)
            b = r["board"]
            extra = {"search": r["summary"], "label": r["summary"]["label"], "seconds": secs}
        else:
            b = self.fixed_board(a)
        text = json.dumps(b)
        return {"board": b, "text": core.board_render(text), "width": b["width"], "height": b["height"],
                "slots": sum(row.count("S") for row in b["tiles"]), "problems": core.board_check(text), **extra}

    def step_weights(self, a: dict) -> list[float]:
        """The learned step-by-step order's weights (a ``weave-route-tune
        --what step`` file)."""
        from .route_model.costs import load
        p = Path(str(a.get("step_weights") or self.step_default or "")).expanduser()
        if not p.is_file():
            raise ApiError(f"no step-order weights at {p}")
        try:
            return load(p, "step")
        except (ValueError, KeyError, TypeError) as e:
            raise ApiError(f"cannot load the step-order weights {p}: {e}") from None

    @staticmethod
    def orders_detail(a: dict, order: Any) -> str:
        """The spider orders a request packs with, in words."""
        if App.is_safe(a):
            return ("your priority list, fixed" if isinstance(order, list)
                    else "one order, fixed before packing: greedy (the fewest columns open at each step)")
        if order == "all":
            where = " on each of the best boards" if App.is_search(a) else ""
            return "the six built-in orders (greedy, frontier, index and 3 shuffled)" + where
        if order == "model":
            k = max(0, int(a.get("samples", 0)))
            return f"the learned order's best guess" + (f" and {k} more drawn from it" if k else "")
        if order == "learned":
            return "the step-by-step order (tuned weights)"
        if isinstance(order, list):
            return f"your priority list of {len(order)} spiders"
        return f"the {order} order"

    def run(self, a: dict, job: Job | None = None) -> dict:
        J = job or _NoJob()
        e = self.get_diagram(a)
        order = a.get("order", "all")
        if isinstance(order, list):
            try:
                order = [int(x) for x in order]
            except (TypeError, ValueError):
                raise ApiError("a priority list is spider ids, comma-separated") from None
        step = {"step_weights": self.step_weights(a)} if order == "learned" and not self.is_safe(a) else {}
        route = self.route(a)
        routing = "learned router weights" if route else "the default router weights"
        t0 = time.time()
        label = learned = None
        J.orders_detail = self.orders_detail(a, order)
        bk = a.get("board") or {}
        if self.is_safe(a):
            text = e["text"]
            so = self.safe_order(a)
            fixed = core.greedy_order(text) if so is None else so
            try:
                w = core.order_width(text, fixed)
            except ValueError as err:
                raise ApiError(str(err)) from None
            outs = len({o["spider"] for o in e["json"]["outputs"]})
            need = w["slots"] + outs + core.SAFE_SPARE
            J.done("boards", f"{'your priority list' if so else 'the greedy order'} has at most {w['slots']} "
                   f"spiders open at once: boards with "
                   f"{need}+ slots ({w['slots']} + {outs} output{'s' if outs != 1 else ''} + {core.SAFE_SPARE} spare)")
            J.done("orders", J.orders_detail)
            J.set("pack", "running", f"safe rules, routing by {routing}")
            J.live = "pack"
            try:
                r, _ = self.safe_board(a, J.progress)
            finally:
                J.live = None
            sch, b, label = r["schedule"], r["board"], r["summary"]["label"]
            n = len(r["summary"]["boards"])
            J.done("boards", J.steps["boards"]["detail"] + f" · {n} boards, one per pattern, size and T count")
            J.done("pack", f"{n} boards × 1 order = {n} packs with the safe rules, routing by {routing}")
        elif self.is_search(a):
            no_walk = bk.get("kind") == "model" and bk.get("no_walk")
            J.set("boards", "running", "the model scores every board" if bk.get("kind") == "model"
                  else "board search: packing boards with the greedy order")
            J.whole = order == "all"
            J.live = "pack" if no_walk else "search"
            try:
                r, _ = self.searched_board(a, J.progress)
            finally:
                J.live = None
            b, label = r["board"], r["summary"]["label"]
            n = len(r["summary"]["candidates"])
            J.done("boards", f"{label}" + ("" if no_walk else f" · {n} boards packed with the greedy order"))
        else:
            J.set("boards", "running", "building the board")
            b = self.fixed_board(a)
            J.done("boards", f"fixed board {b['width']}×{b['height']} tiles, {len(b['t_ports'])} T factories")
        if not self.is_safe(a):
            J.done("orders", J.orders_detail)
        if self.is_safe(a):
            pass
        elif self.is_search(a) and order == "all":
            sch = r["schedule"]
            fin = sum(1 for c in r["summary"]["candidates"] if c.get("finalist"))
            n = len(core.portfolio())
            J.done("pack", f"{fin} board{'s' if fin != 1 else ''} × {n} orders = {fin * n} packs, routing by {routing}")
        else:
            problems = core.board_check(b)
            if problems:
                raise ApiError(f"the board is invalid: {problems[0]}")
            policy = None
            if order == "model":
                policy = self.orderer(str(a.get("order_model") or self.order_model or ""),
                                      max(0, int(a.get("samples", 0))))
            period = int(bk.get("period", 10))
            J.set("pack", "running", f"routing by {routing}")
            J.progress = core._core.Progress()
            J.live = "pack"
            try:
                sch = core.compile(e["json"], b, order, policy=policy, period=period, **route, **step,
                                   **({"progress": J.progress} if policy is not None else {}))["schedule"]
            except ValueError as err:
                raise ApiError(str(err)) from None
            finally:
                J.live = None
            n = sch["policy"]["tried"] if policy is not None else (len(sch.get("orders", [])) or 1)
            J.done("pack", f"{n} pack{'s' if n != 1 else ''}, routing by {routing}")
            if policy is not None:
                p = sch["policy"]
                learned = (f"learned (its order {p['chosen'] + 1} of {p['tried']} won"
                           + (f", {p['failed']} did not fit" if p["failed"] else "") + ")")
        info = {"mode": "placement", "diagram": e["name"], "board": label, "seconds": time.time() - t0,
                "orders": sch.get("orders", []), "learned": learned, "routing": "learned" if route else None}
        tag = {"model": "learned order", "learned": "step-by-step order"}.get(order, order) \
            if isinstance(order, str) else "given order"
        if self.is_safe(a):
            tag = "safe pass" + (", given order" if isinstance(order, list) else "")
        name = a.get("name") or (e["name"] if order == "all" and not self.is_safe(a)
                                 else f"{e['name']} · {tag}")
        if route and not a.get("name"):
            name += " · learned routing"
        out = self.add_run(name, sch, info)
        won = (("the learned order's best guess won" if p["chosen"] == 0 else f"the learned order's draw {p['chosen']} won")
               if learned else f"the {sch.get('order')} order won" if sch.get("order") else "")
        if self.is_safe(a):
            won = f"the smallest of {len(r['summary']['boards'])} boards"
        J.done("keep", f"volume {out['volume']} ({out['width']}×{out['height']} tiles, {out['steps']} steps)"
               + (f", {won}" if won else ""))
        return out

    # ------------------------------------------------------------ jobs
    def start(self, a: dict) -> dict:
        """Start a whole compile in the background: ``source`` (``{"kind":
        "fixture", "name"}``, ``{"kind": "file", "name", "text"}``, or a
        circuit as for ``compile`` with ``"kind": "qasm"`` or ``"random"``),
        then the ``run`` options and ``check``. ``progress`` follows it."""
        src = a.get("source") or {}
        if src.get("kind") not in ("fixture", "file", "qasm", "random"):
            raise ApiError("source kind is fixture, file, qasm or random")
        with self.lock:
            jid = max(self.jobs, default=-1) + 1
            job = self.jobs[jid] = Job(jid)
        job.set("input", "running")
        threading.Thread(target=self._pipeline, args=(job, a), daemon=True).start()
        return {"job": jid}

    def _pipeline(self, job: Job, a: dict) -> None:
        try:
            src = a["source"]
            if src["kind"] in ("fixture", "file"):
                info = self.fixture(src) if src["kind"] == "fixture" else self.diagram(src)
                job.done("input", f"diagram file {info['name']}: {info['spiders']} spiders")
                job.done("zx", "already simplified in the diagram file")
                job.done("flow", "already in the diagram file")
            else:
                info = self.compile(src, report=job.done)
                job.done("flow", job.steps["flow"]["detail"] + " · " + info.get("message", "").split(": ", 1)[-1])
            job.diagram = info
            args = {k: v for k, v in a.items() if k not in ("source", "check")}
            args["diagram"] = info["id"]
            r = self.run(args, job)
            job.run = r
            if a.get("check"):
                job.set("check", "running", "volume checker and replay")
                c = self.check({"run": r["id"]})
                f = c["check"]["findings"]
                rep = c["replay"] or {}
                job.set("check", "done" if not f and rep.get("status") in ("equal", "too large") else "error",
                        ("volume checker: no findings" if not f else f"volume checker: {f} findings")
                        + f" · replay: {rep.get('status', '?')}")
                job.run = c
            else:
                job.set("check", "skipped", "off")
            try:
                job.board = self.board(args)
            except (ApiError, ValueError):
                pass
        except Exception as e:  # noqa: BLE001 - shown in the page, whatever went wrong
            job.error = str(e) if not isinstance(e, KeyError) else f"missing {e}"
            for s in job.steps.values():
                if s["state"] in ("running", "waiting"):
                    s.update(state="error", detail=job.error)
        finally:
            job.finished = True

    def progress(self, a: dict) -> dict:
        with self.lock:
            job = self.jobs.get(int(a.get("job", -1)))
        if job is None:
            raise ApiError("no such job")
        return job.view()

    def open(self, a: dict) -> dict:
        f = json.loads(a["text"])
        if f.get("format") != "lattice-schedule" or not isinstance(f.get("spiders"), list):
            raise ApiError("not a schedule (lattice-schedule) file")
        if "instructions" not in f:
            from .schedule import schedule_file
            f = schedule_file(f)
        return self.add_run(a.get("name") or "opened", f, {"mode": "opened"})

    def check(self, a: dict) -> dict:
        from .schedule_replay import check
        from .volume_check import check_volume
        with self.lock:
            r = self.get_run(int(a["run"]))
        findings = check_volume(r["file"])
        status, message = check(r["file"])
        with self.lock:
            r["check"] = findings
            r["replay"] = {"status": status, "message": message}
            return self.run_info(r)

    def delete(self, a: dict) -> dict:
        with self.lock:
            self.runs = [r for r in self.runs if r["id"] != int(a["run"])]
        return self.state(a)

    # ------------------------------------------------------------ pages
    def view(self, q: dict) -> str:
        ids = [int(x) for x in q.get("runs", [""])[0].split(",") if x.strip().isdigit()]
        with self.lock:
            runs = [(r["name"], r["file"]) for r in (self.get_run(i) for i in ids[:2])]
        return layers_page(runs) if runs else page("viz.html")

    def download(self, what: str) -> tuple[str, str, str]:
        rid, _, ext = what.partition(".")
        with self.lock:
            r = self.get_run(int(rid))
        if ext == "lli":
            return f"schedule-{rid}.lli", "\n".join(r["file"]["instructions"]) + "\n", "text/plain; charset=utf-8"
        if ext == "json":
            return f"schedule-{rid}.json", json.dumps(r["file"]) + "\n", "application/json"
        raise ApiError("bad download")


API = {"state", "fixture", "diagram", "compile", "board", "run", "open", "check", "delete", "start", "progress"}


def handler(app: App):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:
            pass

        def send(self, code: int, body: str, mime: str, extra: dict | None = None) -> None:
            data = body.encode()
            self.send_response(code)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            u = urlparse(self.path)
            try:
                if u.path == "/":
                    self.send(200, page("app.html"), "text/html; charset=utf-8")
                elif u.path == "/view":
                    self.send(200, app.view(parse_qs(u.query)), "text/html; charset=utf-8")
                elif u.path.startswith("/download/"):
                    name, text, mime = app.download(u.path[len("/download/"):])
                    self.send(200, text, mime, {"Content-Disposition": f'attachment; filename="{name}"'})
                elif u.path.startswith("/api/"):
                    self.api(u.path[5:], {})
                else:
                    self.send(404, "not found", "text/plain")
            except (ApiError, ValueError) as e:
                self.send(404, str(e), "text/plain")

        def do_POST(self) -> None:
            u = urlparse(self.path)
            n = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(n).decode() if n else ""
            try:
                args = json.loads(body) if body.strip() else {}
            except json.JSONDecodeError:
                args = {}
            if u.path.startswith("/api/"):
                self.api(u.path[5:], args)
            else:
                self.send(404, "not found", "text/plain")

        def api(self, what: str, args: dict) -> None:
            if what not in API:
                self.send(400, json.dumps({"error": f"unknown request {what}"}), "application/json")
                return
            try:
                out = getattr(app, what)(args)
                self.send(200, json.dumps(out), "application/json")
            except (ApiError, ValueError, KeyError, OSError) as e:
                msg = str(e) if not isinstance(e, KeyError) else f"missing {e}"
                self.send(400, json.dumps({"error": msg}), "application/json")

    return H


def serve(port: int = 8765, examples: str | None = None, open_browser: bool = False,
          model: str | None = None, order_model: str | None = None,
          route_costs: str | None = None, step_weights: str | None = None,
          models: str | None = None) -> None:
    fixtures = Path(examples) if examples else (REPO_FIXTURES if REPO_FIXTURES.is_dir() else None)
    app = App(fixtures, model, order_model, route_costs, step_weights, models)
    srv = ThreadingHTTPServer(("127.0.0.1", port), handler(app))
    url = f"http://127.0.0.1:{port}/"
    print(f"GUI at {url}  (Ctrl-C to stop)")
    if fixtures:
        print(f"  example diagrams: {fixtures}")
    print(f"  models folder: {app.models}")
    for what, path in (("board model", app.model), ("order model", app.order_model),
                       ("step-order weights", app.step_default), ("router weights", app.route_costs)):
        if path:
            print(f"  {what}: {path}" + ("" if Path(path).is_file() else "  (not found)"))
    if open_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
