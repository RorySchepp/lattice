"""Pictures of a volume made with Blender, for the GUI's 3D view: finds the
program, and runs the scene script (``viz/blender_volume.py``) in it."""

from __future__ import annotations

import atexit
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from .pages import blender_script

SLOT = "SCENE = None  # the viewer's data goes here"
MOST_PIXELS, MOST_SAMPLES, MOST_STEPS = 8000, 4096, 2000


def find(path: str | None = None) -> str | None:
    """The Blender program: ``path`` if given, else ``$BLENDER``, the one on
    the search path, or where its installers put it."""
    path = path or os.environ.get("BLENDER")
    if path:
        p = Path(path).expanduser()
        if p.suffix == ".app":
            p = p / "Contents/MacOS/Blender"
        return str(p) if p.is_file() else shutil.which(path)
    mac = "Applications/Blender.app/Contents/MacOS/Blender"
    windows = Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Blender Foundation"
    places = [Path("/") / mac, Path.home() / mac, *sorted(windows.glob("Blender*/blender.exe"), reverse=True)]
    return shutil.which("blender") or next((str(p) for p in places if p.is_file()), None)


def version(program: str) -> int:
    """The first number of the program's version, 0 if it does not say."""
    try:
        out = subprocess.run([program, "--version"], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.TimeoutExpired):
        return 0
    m = re.search(r"Blender (\d+)\.", out)
    return int(m[1]) if m else 0


def script(scene: dict) -> str:
    """The script that makes ``scene``, as the viewer's Save script does."""
    text = blender_script()
    if text.count(SLOT) != 1:
        raise ValueError("the Blender script has no data slot")
    # The scene is a string to read as JSON, so nothing in it is run.
    return text.replace(SLOT, f"SCENE = json.loads({json.dumps(json.dumps(scene))})")


def checked(scene: object) -> dict:
    """The page's scene, if Blender can be asked for it."""
    try:
        pixels, samples = int(scene["pixels"]), int(scene["settings"]["samples"])  # type: ignore[index]
        film = scene.get("animation")  # type: ignore[attr-defined]
        steps, seconds = (int(film["steps"]), float(film["seconds"])) if film else (1, 1.0)
    except (KeyError, TypeError, ValueError):
        raise ValueError("not a scene of the 3D view") from None
    if not 16 <= pixels <= MOST_PIXELS or not 1 <= samples <= MOST_SAMPLES:
        raise ValueError(f"a picture has 16 to {MOST_PIXELS} pixels and 1 to {MOST_SAMPLES} samples")
    if not 1 <= steps <= MOST_STEPS or not 0.1 <= seconds <= 10:
        raise ValueError(f"an animation has 1 to {MOST_STEPS} steps of 0.1 to 10 seconds each")
    return scene  # type: ignore[return-value]


class Render:
    """One picture, or film, in the making; ``view`` says how far it is."""

    def __init__(self, program: str, scene: dict, folder: Path, log: list[str]):
        kind = "mp4" if scene.get("animation") else "png"
        self.files = {k: folder / f"volume.{k}" for k in (kind, "blend")}
        self.made = self.files[kind]
        self.state, self.detail, self.t0, self.seconds = "running", "starting Blender", time.time(), 0.0
        self.last: list[str] = []
        file = folder / "volume.py"
        file.write_text(script(scene), encoding="utf-8")
        self.process = subprocess.Popen(
            [program, "--background", "--factory-startup", *log, "--python-exit-code", "1", "--python", str(file),
             "--", *map(str, self.files.values())],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace")
        atexit.register(self.stop)
        self.reader = threading.Thread(target=self._follow, daemon=True)
        self.reader.start()

    def _follow(self) -> None:
        for line in self.process.stdout:  # type: ignore[union-attr]
            if line.strip():
                self.last = [*self.last[-19:], line.strip()]
            if m := re.match(r"Frame (\d+) of (\d+)$", line):
                self.detail = f"frame {m[1]} of {m[2]}"
            elif line.startswith("Joining the frames"):
                self.detail = "joining the frames"
            elif "png" in self.files and (m := re.search(r"Sample (\d+)/(\d+)", line)):
                self.detail = f"sample {m[1]} of {m[2]}"
        code = self.process.wait()
        atexit.unregister(self.stop)
        self.seconds = time.time() - self.t0
        if self.state == "stopped":
            return
        if code == 0 and self.made.is_file():
            self.state, self.detail = "done", ""
        else:
            why = next((s for s in reversed(self.last) if re.match(r"(\w*Error|Error)\b", s)), None)
            self.state, self.detail = "failed", why or f"Blender stopped with code {code}"

    def stop(self) -> None:
        if self.process.poll() is None:
            self.state, self.detail = "stopped", ""
            self.process.kill()

    def view(self) -> dict:
        return {"state": self.state, "detail": self.detail,
                "seconds": self.seconds or time.time() - self.t0}


class Renders:
    """The GUI's pictures, in a folder that goes when it does. One is made at
    a time: a new one stops the last."""

    def __init__(self, program: str | None):
        self.program = program
        self.folder: tempfile.TemporaryDirectory | None = None
        self.all: list[Render] = []
        self.log: list[str] | None = None
        self.lock = threading.Lock()

    def start(self, scene: object) -> int:
        if not self.program:
            raise ValueError("Blender is not found: install it, or start with weave serve --blender PATH")
        good = checked(scene)
        with self.lock:
            if self.log is None:  # from version 5 it says how far it is only if asked
                self.log = ["--log", "render", "--log-level", "info"] if version(self.program) >= 5 else []
            if self.all:
                self.all[-1].stop()
            if self.folder is None:
                self.folder = tempfile.TemporaryDirectory(prefix="lattice-blender-", ignore_cleanup_errors=True)
            place = Path(self.folder.name) / str(len(self.all))
            place.mkdir()
            self.all.append(Render(self.program, good, place, self.log))
            return len(self.all) - 1

    def get(self, number: object) -> Render:
        try:
            i = int(number)  # type: ignore[call-overload]
            if i < 0:
                raise IndexError
            return self.all[i]
        except (IndexError, TypeError, ValueError):
            raise ValueError("no such picture") from None

    def file(self, what: str) -> tuple[str, bytes, str]:
        """``N.png``, ``N.mp4`` or ``N.blend``: the file's name, content and type."""
        number, _, ext = what.partition(".")
        r = self.get(number)
        if ext not in r.files or r.state != "done":
            raise ValueError("no such picture")
        return (f"volume-{number}.{ext}", r.files[ext].read_bytes(),
                {"png": "image/png", "mp4": "video/mp4"}.get(ext, "application/octet-stream"))
