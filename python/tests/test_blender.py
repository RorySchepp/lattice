"""The 3D tab's pictures (``blender``): with a stand-in for the program and,
where it is installed, with Blender itself."""

from __future__ import annotations

import ast
import json
import struct
import subprocess
import sys
import time

import pytest

from lattice_weave import blender, pages

SCENE = {
    "steps": [1, 1], "pixels": 64, "settings": {"samples": 1}, "ink": "#16161a",
    "colours": [["Z edge", "#8fb8e8"], ["X edge", "#ee9a90"], ["Hadamard", "#ffd84d"], ["state", "#e6cf8f"]],
    "view": {"yaw": 0.65, "pitch": -0.55, "middle": [1, 0.5, 0.5], "u": 0, "v": 0, "width": 4, "height": 2, "size": 3},
    "tiles": [[0, 0, "#e4e7e9"], [1, 0, "#f1f3f4"]],
    "boxes": [[0.23, 0.23, 0.23, 0.77, 0.77, 0.77, 0, 0, 1, 0, 0], [1.23, 0.23, 0.23, 1.77, 0.77, 0.77, 0, 3, 3, 3, 1]],
    "labels": [[1.5, 0.5, 0.77, 0, "m", 1]],
}
DOT = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="  # a PNG
FILM = dict(SCENE, animation={"steps": 2, "first": 1, "height": 0.5, "seconds": 0.1, "corner": [0, 0], "label": 0.2,
                        "at": [-0.1, -0.1, 2.1, 1.1], "ends": True, "boards": [DOT] * 4})
# Takes Blender's arguments: says how far it is, then writes the two files.
STAND_IN = """#!{python}
import sys, time
if "--version" in sys.argv:
    print("Blender {version}.0.0"); sys.exit()
a = sys.argv[sys.argv.index("--") + 1:]
print("Fra: 1 | Sample 3/64", flush=True)
{body}
"""
WRITES = 'open(a[0], "wb").write(b"PNG " + str("--log" in sys.argv).encode()); open(a[1], "wb").write(b"BLEND")'


def stand_in(folder, body, version=5):
    p = folder / "blender"
    p.write_text(STAND_IN.format(python=sys.executable, body=body, version=version))
    p.chmod(0o755)
    return str(p)


def wait(r, seconds=90):
    end = time.time() + seconds
    while r.view()["state"] == "running" and time.time() < end:
        time.sleep(0.02)
    return r.view()


unix = pytest.mark.skipif(sys.platform == "win32", reason="the stand-in is a Unix script")


def test_the_scene_is_data_in_the_script():
    evil = dict(SCENE, ink='"); import os; os.abort() #\n\'\'\' \\ </script>')
    text = blender.script(evil)
    [line] = [n for n in ast.parse(text).body if isinstance(n, ast.Assign) and n.targets[0].id == "SCENE"]
    assert isinstance(line.value, ast.Call) and json.loads(line.value.args[0].value) == evil


def test_the_viewer_holds_the_script():
    html = pages.page("viz.html")
    held = html.split('<script id="blender-script" type="text/plain">')[1].split("</script>")[0]
    assert held == pages.blender_script() and held.count(blender.SLOT) == 1
    assert blender.SLOT in html.replace(held, "")  # what the page fills in


@pytest.mark.parametrize("scene", [None, [], {}, dict(SCENE, pixels=10**6), dict(SCENE, settings={"samples": 0}),
                                   dict(SCENE, pixels="x"),
                                   dict(FILM, animation={"steps": 2}), dict(FILM, animation={"steps": 2, "seconds": 99}),
                                   dict(FILM, animation={"steps": 10**6, "seconds": 1})])
def test_bad_scenes_are_refused(scene, tmp_path):
    with pytest.raises(ValueError):
        blender.Renders("blender").start(scene)


def test_no_blender(monkeypatch, tmp_path):
    assert blender.find(str(tmp_path / "none")) is None
    monkeypatch.setenv("BLENDER", str(tmp_path / "none"))
    assert blender.find() is None
    with pytest.raises(ValueError, match="not found"):
        blender.Renders(None).start(SCENE)


@unix
@pytest.mark.parametrize("version", [4, 5])
def test_a_picture_is_made(tmp_path, version):
    R = blender.Renders(blender.find(stand_in(tmp_path, WRITES, version)))
    n = R.start(SCENE)
    assert wait(R.get(n))["state"] == "done"
    # Only later versions know the names of log levels.
    assert R.file(f"{n}.png") == (f"volume-{n}.png", f"PNG {version >= 5}".encode(), "image/png")
    assert R.file(f"{n}.blend")[1] == b"BLEND"
    for bad in ("7.png", "-1.png", f"{n}.py", "../x.png", ""):
        with pytest.raises(ValueError):
            R.file(bad)


@unix
def test_an_animation_is_followed_by_its_frames(tmp_path):
    R = blender.Renders(stand_in(tmp_path, 'print("Frame 7 of 9", flush=True); print("Sample 1/16", flush=True); time.sleep(.3); ' + WRITES))
    n = R.start(FILM)
    seen = set()
    while (v := R.get(n).view())["state"] == "running":
        seen.add(v["detail"])
        time.sleep(0.01)
    assert v["state"] == "done" and "frame 7 of 9" in seen and not any("sample" in s for s in seen)
    assert R.file(f"{n}.mp4")[0::2] == (f"volume-{n}.mp4", "video/mp4")
    with pytest.raises(ValueError):
        R.file(f"{n}.png")


@unix
def test_a_failure_is_told(tmp_path):
    R = blender.Renders(stand_in(tmp_path, 'print("ValueError: no such thing"); print("Blender quit"); sys.exit(1)'))
    v = wait(R.get(R.start(SCENE)))
    assert (v["state"], v["detail"]) == ("failed", "ValueError: no such thing")


@unix
def test_stopping(tmp_path):
    R = blender.Renders(stand_in(tmp_path, "time.sleep(60)"))
    first = R.get(R.start(SCENE))
    end = time.time() + 30
    while first.view()["detail"] != "sample 3 of 64" and time.time() < end:
        time.sleep(0.02)
    assert first.view()["detail"] == "sample 3 of 64"
    second = R.get(R.start(SCENE))  # a new one stops the last
    assert wait(first)["state"] == "stopped"
    second.stop()
    assert wait(second)["state"] == "stopped" and second.process.wait(10) is not None
    with pytest.raises(ValueError):
        R.file("1.png")


@pytest.mark.skipif(blender.find() is None, reason="Blender is not installed")
def test_blender_itself(tmp_path):
    R = blender.Renders(blender.find())
    n = R.start(SCENE)
    v = wait(R.get(n))
    assert v["state"] == "done", v
    png = R.file(f"{n}.png")[1]
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and struct.unpack(">II", png[16:24]) == (64, 32)
    assert len(R.file(f"{n}.blend")[1]) > 1000


@pytest.mark.skipif(blender.find() is None, reason="Blender is not installed")
def test_blender_itself_makes_an_animation(tmp_path):
    R = blender.Renders(blender.find())
    n = R.start(FILM)
    v = wait(R.get(n))
    assert v["state"] == "done", v
    mp4 = R.file(f"{n}.mp4")[1]
    assert mp4[4:8] == b"ftyp" and len(mp4) > 1000


# Shows a film's first frame as a picture, and says how light its corners are.
CORNERS = """
import bpy, sys
mp4, png = sys.argv[sys.argv.index("--") + 1:]
s = bpy.data.scenes.new("frame")
r = s.render
r.resolution_x, r.resolution_y, r.resolution_percentage = 600, 1200, 100
r.film_transparent, r.image_settings.file_format, r.filepath = True, "PNG", png
s.view_settings.view_transform = "Standard"
editor = s.sequence_editor_create()
(editor.strips if hasattr(editor, "strips") else editor.sequences).new_movie("film", mp4, 1, 1)
bpy.ops.render.render(write_still=True, scene="frame")
p = bpy.data.images.load(png)
v, (w, h) = list(p.pixels), p.size
print("Corners", *(round(v[4 * (y * w + x)], 2) for x in (2, w - 3) for y in (2, h - 3)))
"""


@pytest.mark.skipif(blender.find() is None, reason="Blender is not installed")
def test_an_animation_is_white_to_its_edges(tmp_path):
    """Also one that is higher than Blender's own 1080 rows."""
    R = blender.Renders(blender.find())
    n = R.start(dict(FILM, pixels=1200, view=dict(FILM["view"], width=2, height=4)))
    v = wait(R.get(n))
    assert v["state"] == "done", v
    (tmp_path / "film.mp4").write_bytes(R.file(f"{n}.mp4")[1])
    (tmp_path / "corners.py").write_text(CORNERS)
    out = subprocess.run([blender.find(), "--background", "--factory-startup", "--python-exit-code", "1", "--python",
                          str(tmp_path / "corners.py"), "--", str(tmp_path / "film.mp4"), str(tmp_path / "frame.png")],
                         capture_output=True, text=True, timeout=90).stdout
    corners = next(x for x in out.splitlines() if x.startswith("Corners")).split()[1:]
    assert len(corners) == 4 and all(float(c) > 0.95 for c in corners), corners
