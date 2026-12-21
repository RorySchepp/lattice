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
                 "step": (".json", "step.json"), "route": (".json", "route.json")}


class ApiError(Exception):
    pass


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

    def compile(self, a: dict) -> dict:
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
            circ = frontend.circuit_from_qasm(a["qasm"])
        try:
            d = frontend.circuit_to_diagram(circ, level, name)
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
        (``routing: "learned"``), or none (breadth-first)."""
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

    def searched_board(self, a: dict) -> tuple[dict, float]:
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

    def board(self, a: dict) -> dict:
        extra: dict[str, Any] = {}
        if self.is_search(a):
            r, secs = self.searched_board(a)
            b = r["board"]
            extra = {"search": r["summary"], "label": r["summary"]["label"], "seconds": secs}
            if "picker" in r:
                extra["picker"] = r["picker"]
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

    def run(self, a: dict) -> dict:
        e = self.get_diagram(a)
        order = a.get("order", "all")
        if isinstance(order, list):
            try:
                order = [int(x) for x in order]
            except (TypeError, ValueError):
                raise ApiError("a priority list is spider ids, comma-separated") from None
        step = {"step_weights": self.step_weights(a)} if order == "learned" else {}
        route = self.route(a)
        t0 = time.time()
        label = learned = None
        if self.is_search(a):
            r, _ = self.searched_board(a)
            b, label = r["board"], r["summary"]["label"]
        else:
            b = self.fixed_board(a)
        if self.is_search(a) and order == "all":
            sch = r["schedule"]
        else:
            problems = core.board_check(b)
            if problems:
                raise ApiError(f"the board is invalid: {problems[0]}")
            policy = None
            if order == "model":
                policy = self.orderer(str(a.get("order_model") or self.order_model or ""),
                                      max(0, int(a.get("samples", 0))))
            period = int((a.get("board") or {}).get("period", 10))
            try:
                sch = core.compile(e["json"], b, order, policy=policy, period=period, **route, **step)["schedule"]
            except ValueError as err:
                raise ApiError(str(err)) from None
            if policy is not None:
                p = sch["policy"]
                learned = (f"learned (its order {p['chosen'] + 1} of {p['tried']} won"
                           + (f", {p['failed']} did not fit" if p["failed"] else "") + ")")
        info = {"mode": "placement", "diagram": e["name"], "board": label, "seconds": time.time() - t0,
                "orders": sch.get("orders", []), "learned": learned, "routing": "learned" if route else None}
        tag = {"model": "learned order", "learned": "step-by-step order"}.get(order, order) \
            if isinstance(order, str) else "given order"
        name = a.get("name") or (e["name"] if order == "all" else f"{e['name']} · {tag}")
        if route and not a.get("name"):
            name += " · learned routing"
        return self.add_run(name, sch, info)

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


API = {"state", "fixture", "diagram", "compile", "board", "run", "open", "check", "delete"}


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
