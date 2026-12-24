"""Builds the web page: the GUI with the compiler in the browser, as files any
web server can give out.

    python site/build.py [OUT_DIR]       (default: site/dist)
    python -m http.server -d site/dist

Needs Rust with ``rustup target add wasm32-unknown-unknown``."""

import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "site"
# Python for the browser, and the packages the compiler needs there, each with
# its SHA-256. NumPy must be a build for Pyodide's own Python and platform
# (cp314, pyemscripten_2026_0).
PYODIDE = "314.0.8"
PYODIDE_FILE = (f"https://registry.npmjs.org/pyodide/-/pyodide-{PYODIDE}.tgz",
                "9a52704e0ae5b07aaacb8e4fed9f1658e8024694a078695ea45ac79dee4cefcb")
WHEELS = [
    ("https://files.pythonhosted.org/packages/17/b2/61f2d05541958d904dd53fc991ad5f40211958b96a78fd79ecc5f3b18d3f/numpy-2.6.0rc1-cp314-cp314-pyemscripten_2026_0_wasm32.whl",
     "e716de8a724cf127b8a0accf200d13cc1f985021dfa99894085ea60c16755da8"),
    ("https://files.pythonhosted.org/packages/b4/5b/8f61eedaf8f9fc6a43b1297f458ad860f800d2e5569a844c40c80ddc7f7a/pyzx-0.10.9-py3-none-any.whl",
     "a1ed779d7f734267d1dfc3226a6c771be1d49a323dfec980364cd20d8dbae8d2"),
    ("https://files.pythonhosted.org/packages/82/3d/14ce75ef66813643812f3093ab17e46d3a206942ce7376d31ec2d36229e7/lark-1.3.1-py3-none-any.whl",
     "c629b661023a014c37da873b4ff58a817398d12635d3bbb2c5a03be7fe5d1e12"),
    ("https://files.pythonhosted.org/packages/62/3b/1be88874b4a3ba59026e1eb28bf3a1e9b56641162e86cbfd38baeb3282d9/tqdm-4.70.2-py3-none-any.whl",
     "5420da0446299e28e4ffacbf567e78f76c304202c830ce2d8333284137ec592e"),
    ("https://files.pythonhosted.org/packages/df/80/fc9d01d5ed37ba4c42ca2b55b4339ae6e200b456be3a1aaddf4a9fa99b8c/pyperclip-1.11.0-py3-none-any.whl",
     "299403e9ff44581cb9ba2ffeed69c7aa96a008622ad0c46cb575ca75b5b84273"),
]


def fetch(url: str, sha256: str) -> bytes:
    with urllib.request.urlopen(url) as r:
        data = r.read()
    if (got := hashlib.sha256(data).hexdigest()) != sha256:
        raise SystemExit(f"{url}: sha256 {got}, not {sha256}")
    return data


def core() -> bytes:
    env = {**os.environ, "CARGO_PROFILE_RELEASE_STRIP": "true", "CARGO_PROFILE_RELEASE_DEBUG": "0"}
    subprocess.run(["cargo", "build", "--release", "--target", "wasm32-unknown-unknown", "-p", "weave-web"],
                   cwd=ROOT, env=env, check=True)
    target = Path(os.environ.get("CARGO_TARGET_DIR") or ROOT / "target")
    return (target / "wasm32-unknown-unknown/release/weave_web.wasm").read_bytes()


def pyodide(out: Path) -> None:
    out.mkdir()
    with tarfile.open(fileobj=io.BytesIO(fetch(*PYODIDE_FILE))) as t:
        for f in ("pyodide.mjs", "pyodide.asm.mjs", "pyodide.asm.wasm", "python_stdlib.zip", "pyodide-lock.json"):
            (out / f).write_bytes(t.extractfile(f"package/{f}").read())


def app() -> bytes:
    """The Python package, the example diagrams and the board networks, at
    their places in the repository."""
    files = [HERE / "boot.py", *(p for p in (ROOT / "python/lattice_weave").rglob("*") if p.suffix in (".py", ".html")),
             *(ROOT / "crates/lattice-weave/tests/fixtures/diagrams").glob("*.json"),
             *(ROOT / "models/board").glob("*.npz")]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(files):
            z.writestr(zipfile.ZipInfo(str(p.relative_to(ROOT))), p.read_bytes(), zipfile.ZIP_DEFLATED)
    return buf.getvalue()


def build(out: Path) -> None:
    out.mkdir(parents=True)
    pyodide(out / f"pyodide-{PYODIDE}")
    names = []
    (out / "wheels").mkdir()
    for url, sha256 in WHEELS:
        names.append(url.rpartition("/")[2])
        (out / "wheels" / names[-1]).write_bytes(fetch(url, sha256))
    parts = {"pyodide": f"../pyodide-{PYODIDE}/", "wheels": [f"../wheels/{n}" for n in names]}
    files = {"core.wasm": core(), "app.zip": app(), "parts.json": json.dumps(parts).encode(),
             **{f: (HERE / f).read_bytes() for f in ("site.js", "worker.mjs")}}
    # What changes with the repository is in a folder named by its content, so
    # a browser never mixes two versions.
    ours = hashlib.sha256(b"".join(files[k] for k in sorted(files))).hexdigest()[:12]
    (out / ours).mkdir()
    for name, data in files.items():
        (out / ours / name).write_bytes(data)
    page = (ROOT / "python/lattice_weave/viz/app.html").read_text(encoding="utf-8")
    if page.count("</head>") != 1:
        raise SystemExit("app.html: not one </head>")
    (out / "index.html").write_text(page.replace("</head>", f'<script src="{ours}/site.js"></script>\n</head>'), encoding="utf-8")


if __name__ == "__main__":
    dist = Path(sys.argv[1] if len(sys.argv) > 1 else HERE / "dist").resolve()
    if dist.exists() and not (dist / "index.html").is_file() and any(dist.iterdir()):
        raise SystemExit(f"{dist} holds something else")
    with tempfile.TemporaryDirectory() as tmp:
        build(Path(tmp) / "dist")
        shutil.rmtree(dist, ignore_errors=True)
        shutil.copytree(Path(tmp) / "dist", dist)
    size = sum(p.stat().st_size for p in dist.rglob("*") if p.is_file())
    print(f"{dist}: {size / 1e6:.1f} MB")
