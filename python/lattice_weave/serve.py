"""The GUI server (``weave serve``): the page ``viz/app.html`` and a small
JSON API over the core, the front end, the checker and the replay, all in
this process. State (diagrams, runs) lives in memory."""

from __future__ import annotations

import json
import math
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


# The board picker's exported files (``.npz``, see ``board_model.npgraph``)
# in the models folder, and the ones preferred as the default.
BOARD_MODELS = ("board", ".npz", ("board-net.npz", "board-graph.npz"))
# The same for the learned spider order (``order_model.nporder``).
ORDER_MODELS = ("order", ".npz", ("order.npz",))
# And for the router's learned weights (``route_model.costs``).
ROUTE_MODELS = ("route", ".json", ("route-big.json",))


class ApiError(Exception):
    pass


# The compile's steps, in order, as the page shows them: the safe single
# pass (``single.compile_safe``), then the checks.
STEPS = [("input", "Circuit"), ("zx", "ZX simplification"), ("flow", "Flow (gflow)"),
         ("order", "Spider order"), ("width", "Width"), ("board", "Safe board"),
         ("pack", "Pack: place and route"), ("check", "Check")]


class Job:
    """One compile run in the background (``start``): each step's state
    (pending, running, done, skipped or error) and detail and, at the end,
    the run or the error."""

    def __init__(self, jid: int):
        self.id = jid
        self.steps = {k: {"key": k, "label": label, "state": "pending", "detail": "", "note": ""} for k, label in STEPS}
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

    def done(self, key: str, detail: str = "", note: str = "") -> None:
        """Step ``key`` is done (``note``: a warning about it); the next
        pending step is running."""
        self.set(key, "done", detail)
        self.steps[key]["note"] = note
        keys = [k for k, _ in STEPS]
        for k in keys[keys.index(key) + 1:]:
            if self.steps[k]["state"] == "pending":
                self.set(k, "running")
            break

    def view(self) -> dict:
        """The steps as the page shows them now."""
        return {"job": self.id, "steps": [dict(self.steps[k]) for k, _ in STEPS], "finished": self.finished,
                "error": self.error, "run": self.run, "diagram": self.diagram, "board": self.board,
                "seconds": time.time() - self.t0}


class _NoJob(Job):
    """A job nobody watches (the plain ``run`` request)."""

    def __init__(self) -> None:
        super().__init__(-1)


class App:
    def __init__(self, fixtures: Path | None, model: str | None = None, models: str | Path | None = None,
                 order_model: str | None = None):
        self.fixtures = fixtures
        self.models = Path(models).expanduser().resolve() if models else REPO_MODELS
        self.model = self.default_model(model, self.model_files())
        self.order_model = self.default_model(order_model, self.model_files(ORDER_MODELS), ORDER_MODELS)
        self.route_model = self.default_model(None, self.model_files(ROUTE_MODELS), ROUTE_MODELS)
        self.scorers: dict[tuple, Any] = {}
        self.lock = threading.Lock()
        self.diagrams: list[dict] = []   # {id, name, text, json}
        self.runs: list[dict] = []       # {id, name, file, check, replay, info}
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
        return v

    def model_files(self, kind: tuple = BOARD_MODELS) -> list[str]:
        """The board picker's files (or ``kind``'s) in the models folder."""
        use, ext, _ = kind
        return [str(p) for p in sorted((self.models / use).glob(f"*{ext}")) if p.is_file()]

    def default_model(self, given: str | None, files: list[str], kind: tuple = BOARD_MODELS) -> str | None:
        """The model file a compile starts with: the one given (a path, or a
        file name in its folder), else the preferred file, else the first."""
        use, _, preferred = kind
        folder = self.models / use
        if given:
            p = Path(given).expanduser()
            if not p.is_file() and (folder / given).is_file():
                p = folder / given
            return str(p.resolve())
        for name in preferred:
            if str(folder / name) in files:
                return str(folder / name)
        return next(iter(files), None)

    def state(self, a: dict) -> dict:
        from . import single
        names = sorted(p.stem for p in self.fixtures.glob("*.json")) if self.fixtures else []
        with self.lock:
            return {"model_files": self.model_files(), "model": self.model,
                    "order_files": self.model_files(ORDER_MODELS), "order_model": self.order_model,
                    "route_files": self.model_files(ROUTE_MODELS), "route_model": self.route_model,
                    "route_features": core.route_features(), "route_weights": self.route_weights(),
                    "orders": single.ORDERS, "inputs": single.INPUTS, "fixtures": names,
                    "diagrams": [self.diagram_info(e) for e in self.diagrams],
                    "runs": [self.run_info(r) for r in self.runs]}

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

    def scorer(self, path: str, what: str = "board picker") -> Any:
        """The board picker (or the order model) in an exported file, loaded
        once per file and version on disk."""
        if not path:
            raise ApiError(f"no {what} given: choose its .npz file")
        p = Path(path).expanduser()
        if not p.is_file():
            raise ApiError(f"no {what} at {p}")
        key = (what, str(p.resolve()), p.stat().st_mtime)
        with self.lock:
            if key in self.scorers:
                return self.scorers[key]
        from . import single
        try:
            m = single.load_scorer(p) if what == "board picker" else single.load_order_model(p)
        except Exception as e:  # noqa: BLE001 - a bad file is the user's to fix
            raise ApiError(f"cannot load the {what} {p}: {e}") from None
        with self.lock:
            self.scorers[key] = m
        return m

    def route_weights(self, path: str | None = None) -> list[float] | None:
        """The router's learned weights in a file (the default one if none
        is given; None, the packer's built-in ones, if there is no file)."""
        from .route_model import costs
        p = path or self.route_model
        if not p:
            return None
        try:
            return costs.load(Path(p).expanduser())
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise ApiError(f"cannot load the router weights {p}: {e}") from None

    def routing(self, a: dict) -> tuple[list[float] | None, str]:
        """The router's cell weights a request asks for (``routing``:
        "learned", with a file in ``route_model``; "set", the numbers in
        ``route_costs``; "constant", every built cell alike) and their name."""
        kind = a.get("routing") or "learned"
        n = len(core.route_features())
        if kind == "learned":
            return self.route_weights(a.get("route_model")), "learned weights"
        if kind == "constant":
            return [0.0] * n, "constant weight"
        if kind != "set":
            raise ApiError("routing is learned, set or constant")
        try:
            w = [float(x) for x in a.get("route_costs") or []]
        except (TypeError, ValueError):
            w = []
        if len(w) != n or not all(math.isfinite(x) for x in w):
            raise ApiError(f"set weights are {n} numbers")
        return w, "set weights"

    def run(self, a: dict, job: Job | None = None) -> dict:
        """The safe single pass on a diagram: order, width, safe board, one
        pack (``single.compile_safe``)."""
        from . import single
        J = job or _NoJob()
        e = self.get_diagram(a)
        spec = a.get("board")
        where = a.get("inputs") or "spread"
        if where not in single.INPUTS and not (where == "board" and spec):
            raise ApiError(f"the input layout is one of {', '.join(single.INPUTS)}")
        scorer = None if spec else self.scorer(str(a.get("model") or self.model or ""))
        costs, routing = self.routing(a)
        kind = a.get("order") or "auto"
        if kind not in single.ORDERS:
            raise ApiError(f"the spider order is one of {', '.join(single.ORDERS)}")
        given = None
        if kind == "given":
            try:
                given = [int(x) for x in a.get("given") or []]
            except (TypeError, ValueError):
                raise ApiError("a priority list is spider ids, comma-separated") from None
        om = (self.scorer(str(a.get("order_model") or self.order_model or ""), "order model")
              if kind == "learned" else None)
        t0 = time.time()
        J.set("order", "running")
        try:
            board = single.user_board(e["json"], spec) if spec else None
            r = single.compile_safe(e["json"], scorer, report=J.done, order=kind, board=board, route_costs=costs, inputs=where,
                                    seed=int(a.get("seed") or 1), given=given, order_model=om)
        except ValueError as err:
            raise ApiError(str(err)) from None
        sch, b, sm = r["schedule"], r["board"], r["summary"]
        J.done("pack", f"{routing}: volume {sch['volume']}, {sch['steps']} steps"
                       + (f", inputs: {single.INPUTS[sm['inputs']].lower()}" if where == "best" else ""))
        J.board = {"board": b, "label": sm["label"]}
        info = {"mode": "placement", "diagram": e["name"], "board": sm["label"], "seconds": time.time() - t0}
        extra = [] if kind == "auto" else [sm["order"].replace(" (fixed)", "")]
        extra += ["your board"] if spec else []
        extra += [] if where in ("spread", "board") else [f"inputs {where}"]
        extra += [] if routing == "learned weights" else [routing]
        name = " · ".join([e["name"], *extra])
        return self.add_run(a.get("name") or name, sch, info)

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
                job.done("input", f"{info['name']}: {info['spiders']} spiders")
                job.done("zx", "from the file")
                job.done("flow", "from the file")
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
        except Exception as e:  # noqa: BLE001 - shown in the page, whatever went wrong
            job.error = str(e) if not isinstance(e, KeyError) else f"missing {e}"
            for s in job.steps.values():
                if s["state"] == "running":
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


API = {"state", "fixture", "diagram", "compile", "run", "open", "check", "delete", "start", "progress"}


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
          model: str | None = None, models: str | None = None, order_model: str | None = None) -> None:
    fixtures = Path(examples) if examples else (REPO_FIXTURES if REPO_FIXTURES.is_dir() else None)
    app = App(fixtures, model, models, order_model)
    srv = ThreadingHTTPServer(("127.0.0.1", port), handler(app))
    url = f"http://127.0.0.1:{port}/"
    print(f"GUI at {url}  (Ctrl-C to stop)")
    if fixtures:
        print(f"  example diagrams: {fixtures}")
    print(f"  models folder: {app.models}")
    if app.model:
        print(f"  board picker: {app.model}" + ("" if Path(app.model).is_file() else "  (not found)"))
    if app.order_model:
        print(f"  order model: {app.order_model}" + ("" if Path(app.order_model).is_file() else "  (not found)"))
    if open_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
