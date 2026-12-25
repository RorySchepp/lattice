"""PDFs of the viewer's LaTeX figures, for the GUI: finds LaTeX and runs it."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from .pages import board_package

SECONDS = 90
"""How long one figure may take."""
KEPT = 20
"""How many PDFs are kept; older ones go."""


def find(name: str = "pdflatex") -> str | None:
    """The program ``name``, on the search path or where MacTeX puts it."""
    mac = Path("/Library/TeX/texbin") / name
    return shutil.which(name) or (str(mac) if mac.is_file() else None)


def reason(log: str) -> str:
    """The first error in LaTeX's log, with the line of the figure it is at."""
    lines = log.splitlines()
    i = next((i for i, s in enumerate(lines) if s.startswith("!")), None)
    if i is None:
        return "LaTeX failed without saying why"
    at = next((m[1] for s in lines[i:i + 15] if (m := re.match(r"l\.(\d+)", s))), None)
    return lines[i][1:].strip() + (f" (line {at})" if at else "")


def _run(program: str, text: str) -> tuple[bytes | None, str]:
    with tempfile.TemporaryDirectory(prefix="lattice-tex-") as folder:
        Path(folder, "figure.tex").write_text(text, encoding="utf-8")
        Path(folder, "latticeboard.sty").write_text(board_package(), encoding="utf-8")
        # It runs no other programs, and opens and writes files here only.
        env = {**os.environ, "openin_any": "p", "openout_any": "p", "max_print_line": "1000"}
        try:
            r = subprocess.run([program, "-interaction=nonstopmode", "-halt-on-error", "-no-shell-escape", "figure.tex"],
                               cwd=folder, env=env, stdin=subprocess.DEVNULL, capture_output=True, timeout=SECONDS)
        except subprocess.TimeoutExpired:
            raise ValueError(f"LaTeX took more than {SECONDS} seconds: choose a smaller figure") from None
        pdf = Path(folder, "figure.pdf")
        if r.returncode == 0 and pdf.is_file():
            return pdf.read_bytes(), ""
        return None, r.stdout.decode("utf-8", "replace")


class Figures:
    """The PDFs made, by number."""

    def __init__(self) -> None:
        self.program = find()
        self.made: dict[int, bytes] = {}
        self.count = 0
        self.lock = threading.Lock()

    def make(self, text: object) -> dict:
        if not self.program:
            raise ValueError("LaTeX is not found on this computer")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("no LaTeX given")
        t0 = time.time()
        pdf, log = _run(self.program, text)
        # LuaLaTeX has room for larger figures.
        if pdf is None and "TeX capacity exceeded" in log and (lua := find("lualatex")):
            pdf, log = _run(lua, text)
        if pdf is None:
            why = reason(log)
            raise ValueError("LaTeX: " + why + (": choose fewer steps" if "capacity exceeded" in why else ""))
        with self.lock:
            number, self.count = self.count, self.count + 1
            self.made[number] = pdf
            for old in sorted(self.made)[:-KEPT]:
                del self.made[old]
        return {"pdf": number, "seconds": time.time() - t0}

    def file(self, what: str) -> bytes:
        """``N.pdf``."""
        number, _, ext = what.partition(".")
        with self.lock:
            if ext != "pdf" or not number.isdigit() or int(number) not in self.made:
                raise ValueError("no such figure")
            return self.made[int(number)]
