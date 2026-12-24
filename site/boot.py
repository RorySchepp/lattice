"""The GUI's server side on the web page: ``serve.App`` inside the browser,
run by ``worker.mjs`` (Pyodide) with its ``core`` for the Rust core and its
``post`` to send a compile's steps to the page."""

import json
import sys
import types

import js

_core = types.ModuleType("lattice_weave._core")


def _call(name: str, args: str) -> str:
    out = js.core(name, args)
    if out[0] == "!":
        raise ValueError(out[1:])
    return out[1:]


_core.call = _call
sys.modules["lattice_weave._core"] = _core

from lattice_weave import serve  # noqa: E402


class App(serve.App):
    def launch(self, job: serve.Job, a: dict) -> None:
        """The compile, now: the worker has one thread. The page hears of each
        step as it changes."""
        plain = job.set

        def told(*args: str) -> None:
            plain(*args)
            js.post(json.dumps(job.view()))

        job.set = told
        self._pipeline(job, a)
        js.post(json.dumps(job.view()))


app = App(serve.REPO_FIXTURES)


def ask(what: str, args: str) -> str:
    a = json.loads(args)
    if what == "view":
        return json.dumps(app.view({"runs": [",".join(map(str, a["runs"]))]}))
    if what == "download":
        return json.dumps(app.download(a["what"]))
    return json.dumps(serve.answer(app, what, a))


import numpy  # noqa: E402, F401  (now, not in the first compile)
import pyzx  # noqa: E402, F401
