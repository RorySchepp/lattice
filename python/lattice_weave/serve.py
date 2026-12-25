"""The GUI server (``weave serve``): the page ``viz/app.html`` and a small
JSON API over the core, the front end, the checkers and ``verify``, in
this process (but the proof, which has a time limit, in one of its own). State (diagrams, runs) lives in memory."""

from __future__ import annotations

import json
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from . import blender, latex
from . import models as model_files
from .pages import layers_page, page

REPO_FIXTURES = Path(__file__).resolve().parents[2] / "crates/lattice-weave/tests/fixtures/diagrams"


PROOF_SECONDS = 60
"""How long a check may take to prove that a schedule is its circuit."""


class ApiError(Exception):
    pass


# The compile's steps, in order, as the page shows them: the safe single
# pass (``single.compile_safe``) with free T states, then the checks.
STEPS = [("input", "Circuit"), ("zx", "ZX simplification"), ("flow", "Flow (gflow)"),
         ("order", "Spider order"), ("width", "Width"), ("board", "Safe board"),
         ("pack", "Pack: place and route"), ("check", "Check")]


class Job:
    """One compile run in the background (``start``): each step's state
    (pending, running, done, skipped or error) and detail and, at the end,
    the run or the error."""

    def __init__(self, jid: int):
        self.id = jid
        self.steps = {k: {"key": k, "label": label, "state": "pending", "detail": ""} for k, label in STEPS}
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
                 blender_path: str | None = None):
        self.fixtures = fixtures
        self.models = Path(models).expanduser().resolve() if models else model_files.FOLDER
        self.model = model_files.default(model, self.models)
        self.scorers: dict[tuple, Any] = {}
        self.lock = threading.Lock()
        self.diagrams: list[dict] = []   # {id, name, text, json}
        self.runs: list[dict] = []       # {id, name, file, check, circuit, info}
        self.jobs: dict[int, Job] = {}
        self.renders = blender.Renders(blender.find(blender_path))
        self.figures = latex.Figures()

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
        for k in ("steps", "volume", "cells_used", "order", "operations"):
            v[k] = f.get(k)
        v["width"], v["height"] = f["board"]["width"], f["board"]["height"]
        v["check"] = None if r["check"] is None else {"findings": len(r["check"]),
                                                      "first": r["check"][0] if r["check"] else None}
        v["circuit"] = r["circuit"]
        return v

    def state(self, a: dict) -> dict:
        names = sorted(p.stem for p in self.fixtures.glob("*.json")) if self.fixtures else []
        files = model_files.files(self.models)
        with self.lock:
            return {"model_files": files, "model": self.model, "fixtures": names,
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
            r = {"id": rid, "name": name, "file": file, "check": None, "circuit": None, "info": info}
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
        level = a.get("level", "partial-clifford")
        if level not in frontend.LEVELS:
            raise ApiError("level is " + ", ".join(frontend.LEVELS))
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
        if a.get("check_matrix") and circ.qubits <= 8 and not frontend.matches_circuit(d, circ):
            raise ApiError("front end: the diagram does not match the circuit's matrix")
        info = self.add_diagram(name, json.dumps(d))
        info["message"] = msg
        return info

    def scorer(self, path: str) -> Any:
        """The board network in an exported file, loaded once per file and
        version on disk."""
        if not path:
            raise ApiError("no board network given: choose its .npz file")
        p = Path(path).expanduser()
        if not p.is_file():
            raise ApiError(f"no board network at {p}")
        key = (str(p.resolve()), p.stat().st_mtime)
        with self.lock:
            if key in self.scorers:
                return self.scorers[key]
        from . import single
        try:
            m = single.load_scorer(p)
        except Exception as e:  # noqa: BLE001 - a bad file is the user's to fix
            raise ApiError(f"cannot load the board network {p}: {e}") from None
        with self.lock:
            self.scorers[key] = m
        return m

    def run(self, a: dict, job: Job | None = None) -> dict:
        """One compile of a diagram: order, width, safe board, one
        pack (``single.compile_safe``)."""
        from . import single
        J = job or _NoJob()
        e = self.get_diagram(a)
        kind = a.get("order") or "greedy"
        if kind not in single.ORDERS:
            raise ApiError(f"the spider order is one of {', '.join(single.ORDERS)}")
        scorer = self.scorer(str(a.get("model") or self.model or ""))
        t0 = time.time()
        J.set("order", "running")
        try:
            r = single.compile_safe(e["json"], scorer, report=J.done, order=kind, seed=int(a.get("seed") or 1))
        except ValueError as err:
            raise ApiError(str(err)) from None
        sch, b, sm = r["schedule"], r["board"], r["summary"]
        J.done("pack", f"volume {sch['volume']}, {sch['steps']} steps")
        J.board = {"board": b, "label": sm["label"]}
        info = {"mode": "placement", "diagram": e["name"], "board": sm["label"], "seconds": time.time() - t0}
        name = e["name"] if kind == "greedy" else f"{e['name']} · {sm['order']}"
        return self.add_run(a.get("name") or name, sch, info)

    # ------------------------------------------------------------ jobs
    def start(self, a: dict) -> dict:
        """Start a whole compile in the background: ``source`` (``{"kind":
        "fixture", "name"}``, ``{"kind": "file", "name", "text"}``, or a
        circuit as for ``compile`` with ``"kind": "qasm"`` or ``"random"``),
        then the ``run`` options, ``check`` and ``verify`` (as for ``check``). ``progress`` follows it."""
        src = a.get("source") or {}
        if src.get("kind") not in ("fixture", "file", "qasm", "random"):
            raise ApiError("source kind is fixture, file, qasm or random")
        with self.lock:
            jid = max(self.jobs, default=-1) + 1
            job = self.jobs[jid] = Job(jid)
        job.set("input", "running")
        self.launch(job, a)
        return {"job": jid}

    def launch(self, job: Job, a: dict) -> None:
        """Run the compile beside the requests (the web page, which has one
        thread, does it in its own way: site/boot.py)."""
        threading.Thread(target=self._pipeline, args=(job, a), daemon=True).start()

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
            args = {k: v for k, v in a.items() if k not in ("source", "check", "verify")}
            args["diagram"] = info["id"]
            r = self.run(args, job)
            job.run = r
            if a.get("check"):
                prove = a.get("verify", True)
                job.set("check", "running", "volume, outcomes and circuit" if prove else "volume and outcomes")
                c = self.check({"run": r["id"], "verify": prove})
                f = c["check"]["findings"]
                same = {"equal": "proven equal", "differs": "DIFFERS", "undecided": "not proven",
                        "no circuit": "none to compare with",
                        None: "not verified"}[(c["circuit"] or {}).get("status")]
                job.set("check", "error" if f or same == "DIFFERS" else "done",
                        ("volume and outcomes: no findings" if not f else f"volume and outcomes: {f} findings")
                        + f" · circuit: {same}")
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
        """The volume and outcome checkers and, unless ``verify`` is false,
        the proof that the schedule is its circuit."""
        from .outcome_check import check_outcomes
        from .verify import check
        from .volume_check import check_volume
        with self.lock:
            r = self.get_run(int(a["run"]))
        findings = check_volume(r["file"]) + check_outcomes(r["file"]["instructions"])
        circuit = r["circuit"]  # an earlier proof still holds
        if a.get("verify", True):
            circuit = dict(zip(("status", "message"), check(r["file"], PROOF_SECONDS)))
        with self.lock:
            r["check"], r["circuit"] = findings, circuit
            return self.run_info(r)

    def delete(self, a: dict) -> dict:
        with self.lock:
            self.runs = [r for r in self.runs if r["id"] != int(a["run"])]
        return self.state(a)

    # ------------------------------------------------------------ Blender
    def blender(self, a: dict) -> dict:
        """The Blender program that ``render`` runs, if there is one."""
        return {"program": self.renders.program}

    def render(self, a: dict) -> dict:
        """Start a picture of the 3D view's ``scene``; ``rendering`` follows it
        and ``stop_render`` stops it."""
        return {"render": self.renders.start(a.get("scene"))}

    def rendering(self, a: dict) -> dict:
        return self.renders.get(a.get("render")).view()

    def stop_render(self, a: dict) -> dict:
        r = self.renders.get(a.get("render"))
        r.stop()
        return r.view()

    # ------------------------------------------------------------ LaTeX
    def latex(self, a: dict) -> dict:
        """The LaTeX program that ``tex`` runs, if there is one."""
        return {"program": self.figures.program}

    def tex(self, a: dict) -> dict:
        """The PDF of a whole LaTeX document, the viewer's ``text``."""
        return self.figures.make(a.get("text"))

    # ------------------------------------------------------------ pages
    def view(self, q: dict) -> str:
        ids = [int(x) for x in q.get("runs", [""])[0].split(",") if x.strip().isdigit()]
        with self.lock:
            runs = [(r["name"], r["file"]) for r in (self.get_run(i) for i in ids[:2])]
        return layers_page(runs) if runs else page("viz.html")

    def download(self, what: str) -> tuple[str, str, str]:
        """``ID.json`` the schedule, ``ID.lli`` its instructions, ``ID.zx``
        its diagram (a file the GUI and ``weave place`` read), ``ID.html``
        the viewer showing it: the file's name, text and type."""
        rid, _, ext = what.partition(".")
        with self.lock:
            r = self.get_run(int(rid))
        if ext == "lli":
            return f"schedule-{rid}.lli", "\n".join(r["file"]["instructions"]) + "\n", "text/plain; charset=utf-8"
        if ext == "json":
            return f"schedule-{rid}.json", json.dumps(r["file"]) + "\n", "application/json"
        if ext == "zx":
            return f"diagram-{rid}.json", json.dumps(r["file"]["diagram"], indent=1) + "\n", "application/json"
        if ext == "html":
            return f"view-{rid}.html", layers_page([(r["name"], r["file"])]), "text/html; charset=utf-8"
        raise ApiError("bad download")


API = {"state", "fixture", "diagram", "compile", "run", "open", "check", "delete", "start", "progress",
       "blender", "render", "rendering", "stop_render", "latex", "tex"}


def answer(app: App, what: str, args: dict) -> dict:
    """A request of the page to the JSON API: its result, or ``error``."""
    if what not in API:
        return {"error": f"unknown request {what}"}
    try:
        return getattr(app, what)(args)
    except (ApiError, ValueError, KeyError, OSError) as e:
        return {"error": str(e) if not isinstance(e, KeyError) else f"missing {e}"}


LOCAL = {"127.0.0.1", "localhost"}


def ours(host: str | None, origin: str | None) -> bool:
    """Is a request from this machine's own page? Another site's page names
    itself as the origin, or its own name as the host if that name was made
    to point here."""
    return (host or "").rsplit(":", 1)[0] in LOCAL and origin in (None, f"http://{host}")


def handler(app: App):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:
            pass

        def send(self, code: int, body: str | bytes, mime: str, extra: dict | None = None) -> None:
            data = body if isinstance(body, bytes) else body.encode()
            self.send_response(code)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def refused(self) -> bool:
            if ours(self.headers.get("Host"), self.headers.get("Origin")):
                return False
            self.close_connection = True
            self.send(403, "only for the page on this machine", "text/plain")
            return True

        def do_GET(self) -> None:
            if self.refused():
                return
            u = urlparse(self.path)
            try:
                if u.path == "/":
                    self.send(200, page("app.html"), "text/html; charset=utf-8")
                elif u.path == "/view":
                    self.send(200, app.view(parse_qs(u.query)), "text/html; charset=utf-8")
                elif u.path.startswith("/download/"):
                    name, text, mime = app.download(u.path[len("/download/"):])
                    self.send(200, text, mime, {"Content-Disposition": f'attachment; filename="{name}"'})
                elif u.path.startswith("/render/"):
                    name, data, mime = app.renders.file(u.path[len("/render/"):])
                    how = "attachment" if u.query == "save" else "inline"
                    self.send(200, data, mime, {"Content-Disposition": f'{how}; filename="{name}"'})
                elif u.path.startswith("/tex/"):
                    how = "attachment" if u.query == "save" else "inline"
                    self.send(200, app.figures.file(u.path[len("/tex/"):]), "application/pdf",
                              {"Content-Disposition": f'{how}; filename="figure.pdf"'})
                elif u.path.startswith("/api/"):
                    self.api(u.path[5:], {})
                else:
                    self.send(404, "not found", "text/plain")
            except (ApiError, ValueError) as e:
                self.send(404, str(e), "text/plain")

        def do_POST(self) -> None:
            if self.refused():
                return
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
            out = answer(app, what, args)
            # A job's view has an ``error`` of its own, of the compile.
            self.send(400 if set(out) == {"error"} else 200, json.dumps(out), "application/json")

    return H


def serve(port: int = 8765, examples: str | None = None, open_browser: bool = False,
          model: str | None = None, models: str | None = None, blender_path: str | None = None) -> None:
    fixtures = Path(examples) if examples else (REPO_FIXTURES if REPO_FIXTURES.is_dir() else None)
    app = App(fixtures, model, models, blender_path)
    srv = ThreadingHTTPServer(("127.0.0.1", port), handler(app))
    url = f"http://127.0.0.1:{port}/"
    print(f"GUI at {url}  (Ctrl-C to stop)")
    if fixtures:
        print(f"  example diagrams: {fixtures}")
    print(f"  models folder: {app.models}")
    if app.model:
        print(f"  board network: {app.model}" + ("" if Path(app.model).is_file() else "  (not found)"))
    print(f"  Blender: {app.renders.program or 'not found (--blender PATH)'}")
    if open_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
