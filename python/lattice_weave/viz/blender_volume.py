# A lattice-surgery volume as a Blender scene, saved by Lattice Weave's 3D view.
#
#   blender --background --python THIS_FILE              the picture (.png) and the scene (.blend), beside this file
#   blender --background --python THIS_FILE -- A.png B.blend     or where you say
#   blender --python THIS_FILE                           the scene in Blender's window, not rendered
#
# With an animation asked for, a film (.mp4) of the volume built up step by
# step in place of the picture, with the board on top, at the step it is at.
#
# Time goes up (z). Everything to change is in SCENE, SETTINGS and `material`.
import base64
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

import bpy
import numpy as np

SCENE = None  # the viewer's data goes here

SETTINGS = {
    "samples": 64,        # more: less noise, slower
    "sun": 1.7,           # the light with the shadows
    "ambient": 0.6,       # the light from all sides
    "edge": 0.009,        # half the width of the dark edges, in cells; 0 for none
    "faded": 0.22,        # how opaque the spiders are that are not selected
}
SETTINGS.update(SCENE.get("settings", {}))
FILM = SCENE.get("animation")
FPS = 24
OTHERS = "other spiders"

# The corners of a box are numbered by bits x (4), t (2), y (1), as in the
# viewer. Its sides x-, x+, y-, y+, t-, t+, seen from outside: y is turned
# round below, as the board's runs towards the viewer.
SIDES = np.array([[0, 1, 3, 2], [4, 6, 7, 5], [0, 2, 6, 4], [1, 5, 7, 3], [0, 4, 5, 1], [2, 3, 7, 6]])
# Its edges: two corners and the two sides that meet there.
EDGES = [(a, a | bit) for bit in (4, 2, 1) for a in range(8) if not a & bit]
EDGE_SIDES = [[q for q in range(6) if a in SIDES[q] and b in SIDES[q]] for a, b in EDGES]


def linear(colour):
    """#rrggbb as Blender counts light."""
    c = [int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return (*(v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in c), 1.0)


# ------------------------------------------------------------ the animation
def film():
    """The frames in which something changes, with how high the volume is built:
    each step is there at once, with the board on it."""
    each = max(1, round(FILM["seconds"] * FPS))
    out = [(1, 0.0)] + [(1 + FPS // 2 + step * each, (step + 1) * FILM["height"]) for step in range(FILM["steps"])]
    if FILM["ends"]:  # then the board shows the outputs
        out.append((out[-1][0] + max(each, FPS), out[-1][1]))
    return out


def film_steps():
    """The frame in which each step comes."""
    return [frame for frame, _ in film()[1:1 + FILM["steps"]]]


def frames():
    """The film's length: it ends with two seconds of the whole volume."""
    return film()[-1][0] + 2 * FPS


def show(o, start, end=None):
    """The object is there from frame `start`, until `end`."""
    for frame, hidden in ((1, True), (start, False), (end, True)):
        if frame is not None:
            o.hide_render = o.hide_viewport = hidden
            o.keyframe_insert("hide_render", frame=frame)
            o.keyframe_insert("hide_viewport", frame=frame)


def grow(o, low, high, lid, past):
    """Geometry nodes that build the object up to the board: what is above goes,
    and what the board cuts ends at it (or `past` it), under its lid. `low` and
    `high`, for each point, are the ends of the box it is of."""
    for name, values, on, kind in (("low", low, "POINT", "FLOAT"), ("high", high, "POINT", "FLOAT"), ("lid", lid, "FACE", "FLOAT")):
        o.data.attributes.new(name, kind, on).data.foreach_set("value", np.asarray(values, np.float32))
    tree = bpy.data.node_groups.new("grow " + o.name, "GeometryNodeTree")
    if hasattr(tree, "interface"):
        for way in ("INPUT", "OUTPUT"):
            tree.interface.new_socket("Geometry", in_out=way, socket_type="NodeSocketGeometry")
    else:  # before version 4
        tree.inputs.new("NodeSocketGeometry", "Geometry")
        tree.outputs.new("NodeSocketGeometry", "Geometry")
    nodes, links = tree.nodes, tree.links

    def maths(what, a, b):
        n = nodes.new("ShaderNodeMath")
        n.operation = what
        for i, v in enumerate((a, b)):
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = v
            else:
                links.new(v, n.inputs[i])
        return n.outputs[0]

    def value(name):
        n = nodes.new("GeometryNodeInputNamedAttribute")
        n.data_type = "FLOAT"
        n.inputs["Name"].default_value = name
        return next(s for s in n.outputs if s.enabled and s.name == "Attribute")

    front = nodes.new("ShaderNodeValue")
    front.label = "how high it is built"
    for frame, z in film():
        front.outputs[0].default_value = z
        front.outputs[0].keyframe_insert("default_value", frame=frame)
    z = front.outputs[0]
    above = maths("GREATER_THAN", value("low"), maths("SUBTRACT", z, 1e-4))
    uncut = maths("MULTIPLY", value("lid"), maths("LESS_THAN", value("high"), maths("SUBTRACT", z, 1e-4)))
    cut, place = nodes.new("GeometryNodeDeleteGeometry"), nodes.new("GeometryNodeSetPosition")
    cut.domain = "FACE"
    links.new(nodes.new("NodeGroupInput").outputs[0], cut.inputs["Geometry"])
    links.new(maths("GREATER_THAN", maths("ADD", above, uncut), 0.5), cut.inputs["Selection"])
    links.new(cut.outputs[0], place.inputs["Geometry"])
    apart, whole = nodes.new("ShaderNodeSeparateXYZ"), nodes.new("ShaderNodeCombineXYZ")
    links.new(nodes.new("GeometryNodeInputPosition").outputs[0], apart.inputs[0])
    links.new(apart.outputs[0], whole.inputs[0])
    links.new(apart.outputs[1], whole.inputs[1])
    links.new(maths("MINIMUM", apart.outputs[2], maths("ADD", z, past)), whole.inputs[2])
    links.new(whole.outputs[0], place.inputs["Position"])
    links.new(place.outputs[0], nodes.new("NodeGroupOutput").inputs[0])
    o.modifiers.new("grow", "NODES").node_group = tree


def add_boards(scene):
    """The board that rises: the viewer's Board page at each step, a picture on a
    sheet, just over what it cuts. They hang on one empty object that moves."""
    board = bpy.data.objects.new("board", None)
    scene.collection.objects.link(board)
    for frame, front in film():
        board.location.z = front
        board.keyframe_insert("location", index=2, frame=frame)
    (x0, y0, x1, y1), z = FILM["at"], 0.012
    changes = [1, *film_steps(), *([film()[-1][0]] if FILM["ends"] else [])]
    with tempfile.TemporaryDirectory() as folder:
        for i, data in enumerate(FILM["boards"]):
            name = f"board {i}"
            file = Path(folder) / f"{name}.png"
            file.write_bytes(base64.b64decode(data))
            image = bpy.data.images.load(str(file))
            image.pack()
            o = add(scene, name, [(x0, -y1, z), (x1, -y1, z), (x1, -y0, z), (x0, -y0, z)], [(0, 1, 2, 3)], [printed(name, image)])
            o.data.uv_layers.new(name="UVMap").data.foreach_set("uv", [0, 0, 1, 0, 1, 1, 0, 1])
            o.parent = board
            o.visible_shadow = o.visible_diffuse = o.visible_glossy = False
            show(o, changes[i], changes[i + 1] if i + 1 < len(changes) else None)
    return board


def printed(name, image):
    """The picture as it is, see-through where it is."""
    m = bpy.data.materials.new(name)
    nodes, links = nodes_of(m)
    out = next(n for n in nodes if n.type == "OUTPUT_MATERIAL")
    nodes.remove(next(n for n in nodes if n.type == "BSDF_PRINCIPLED"))
    ink, glow, clear, mix = (nodes.new("ShaderNode" + k) for k in ("TexImage", "Emission", "BsdfTransparent", "MixShader"))
    ink.image, ink.extension = image, "CLIP"
    links.new(ink.outputs["Color"], glow.inputs["Color"])
    links.new(ink.outputs["Alpha"], mix.inputs[0])
    links.new(clear.outputs[0], mix.inputs[1])
    links.new(glow.outputs[0], mix.inputs[2])
    links.new(mix.outputs[0], out.inputs["Surface"])
    if hasattr(m, "surface_render_method"):
        m.surface_render_method = "BLENDED"
    else:
        m.blend_method = "BLEND"
    return m


def shoot(scene, mp4):
    """Render the frames in which something moves, and join them, each for as
    long as it stays, over white. Spiders that are not selected are faded here:
    each frame is made without them, and again with them to lay over it."""
    others = next((c for c in scene.collection.children if c.name.startswith(OTHERS)), None)
    folder = Path(tempfile.mkdtemp(prefix="lattice-film-"))
    try:
        moves, passes, r = film(), [False, True] if others else [False], scene.render
        for i, (frame, _) in enumerate(moves):
            for full in passes:
                scene.frame_set(frame)
                if others:
                    others.hide_render = not full
                r.filepath = str(folder / f"{'full' if full else 'own'}-{i:05}.png")
                bpy.ops.render.render(write_still=True, scene=scene.name)
            print(f"Frame {i + 1} of {len(moves)}", flush=True)
        print("Joining the frames", flush=True)
        length, shown, now = frames(), [], 0
        for frame in range(1, length + 1):
            while now + 1 < len(moves) and moves[now + 1][0] <= frame:
                now += 1
            shown.append(now)
        cut = bpy.data.scenes.new("film")
        cut.frame_start, cut.frame_end = 1, length
        c = cut.render
        c.resolution_x, c.resolution_y, c.resolution_percentage, c.fps = r.resolution_x, r.resolution_y, 100, FPS  # first: the white is made this size
        editor = cut.sequence_editor_create()
        strips = editor.strips if hasattr(editor, "strips") else editor.sequences
        size = "length" if "length" in strips.bl_rna.functions["new_effect"].parameters else "frame_end"
        white = strips.new_effect("white", "COLOR", 1, 1, **{size: length + (size == "frame_end")})
        white.color = (1, 1, 1)
        for channel, full in enumerate(passes, 2):
            name = "full" if full else "own"
            strip = strips.new_image(name, str(folder / f"{name}-00000.png"), channel, 1)
            for i in shown[1:]:
                strip.elements.append(f"{name}-{i:05}.png")
            strip.frame_final_duration = length
            strip.blend_type, strip.blend_alpha = "ALPHA_OVER", SETTINGS["faded"] if full else 1.0
        cut.view_settings.view_transform = "Standard"
        if hasattr(c.image_settings, "media_type"):
            c.image_settings.media_type = "VIDEO"
        c.image_settings.file_format = "FFMPEG"
        c.ffmpeg.format, c.ffmpeg.codec, c.ffmpeg.constant_rate_factor = "MPEG4", "H264", "HIGH"
        c.ffmpeg.audio_codec = "NONE"
        c.use_file_extension, c.filepath = False, str(mp4)
        bpy.ops.render.render(animation=True, scene=cut.name)
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def nodes_of(thing):
    if bpy.app.version < (5, 0):  # later ones always have nodes
        thing.use_nodes = True
    return thing.node_tree.nodes, thing.node_tree.links


def material(name, colour, faded=False, flat=False):
    """Painted, lit by the scene; `flat` and faded ones have the colour itself,
    the faded lighter or darker by side as in the viewer. In an animation what
    is faded is solid, and faded when the frames are joined (`shoot`)."""
    faded = faded and not FILM
    m = bpy.data.materials.new(name + (" faded" if faded else ""))
    m.diffuse_color = linear(colour)  # in the window, before it is rendered
    nodes, links = nodes_of(m)
    paint = next(n for n in nodes if n.type == "BSDF_PRINCIPLED")
    if not flat and not faded:
        paint.inputs["Base Color"].default_value = linear(colour)
        paint.inputs["Roughness"].default_value = 0.65
        return m
    out = next(n for n in nodes if n.type == "OUTPUT_MATERIAL")
    nodes.remove(paint)
    glow = nodes.new("ShaderNodeEmission")
    glow.inputs["Color"].default_value = linear(colour)
    if not faded:
        links.new(glow.outputs[0], out.inputs["Surface"])
        return m

    def maths(what, a, b):
        n = nodes.new("ShaderNodeMath")
        n.operation = what
        for i, v in enumerate((a, b)):
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = v
            else:
                links.new(v, n.inputs[i])
        return n.outputs[0]

    # Only the first faded side a line of sight meets is seen, so that they are
    # one faint layer however many are behind each other. Light that is given
    # off and let through is exact; a mix of paint and clear would be grainy.
    seen = maths("MULTIPLY", maths("LESS_THAN", nodes.new("ShaderNodeLightPath").outputs["Transparent Depth"], 0.5), SETTINGS["faded"])
    strength = seen
    if not flat:
        side, size, light = (nodes.new(k) for k in ("ShaderNodeNewGeometry", "ShaderNodeVectorMath", "ShaderNodeVectorMath"))
        size.operation, light.operation = "ABSOLUTE", "DOT_PRODUCT"
        links.new(side.outputs["Normal"], size.inputs[0])
        links.new(size.outputs["Vector"], light.inputs[0])
        light.inputs[1].default_value = (0.7, 0.85, 1.0)
        strength = maths("MULTIPLY", seen, light.outputs["Value"])
    links.new(strength, glow.inputs["Strength"])
    clear, both = nodes.new("ShaderNodeBsdfTransparent"), nodes.new("ShaderNodeAddShader")
    links.new(maths("SUBTRACT", 1.0, seen), clear.inputs["Color"])
    links.new(glow.outputs[0], both.inputs[0])
    links.new(clear.outputs[0], both.inputs[1])
    links.new(both.outputs[0], out.inputs["Surface"])
    return m


def place(scene, o, faded):
    """In the scene, or if faded in a collection of its own there."""
    into = scene.collection
    if faded:
        into = next((c for c in into.children if c.name.startswith(OTHERS)), None)
        if into is None:
            into = bpy.data.collections.new(OTHERS)
            scene.collection.children.link(into)
    into.objects.link(o)


def add(scene, name, points, quads, materials, which=None, faded=False):
    """An object of four-cornered sides, `which` the material of each."""
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(np.asarray(points, float).tolist(), [], np.asarray(quads, int).tolist())
    for m in materials:
        mesh.materials.append(m)
    if which is not None:
        mesh.polygons.foreach_set("material_index", np.asarray(which, np.int32))
    mesh.update()
    o = bpy.data.objects.new(name, mesh)
    place(scene, o, faded)
    if faded:
        o.visible_shadow = o.visible_diffuse = o.visible_glossy = bool(FILM)
    return o


def corners(low, high):
    """The 8 corners of each box, y turned round."""
    p = np.empty((len(low), 8, 3))
    for i in range(8):
        for axis, bit in ((0, 4), (1, 1), (2, 2)):
            p[:, i, axis] = (high if i & bit else low)[:, axis]
    p[:, :, 1] *= -1
    return p


def add_boxes(scene, name, boxes, faded):
    """Boxes [x0, y0, t0, x1, y1, t1, open sides as bits, three colours]."""
    if not boxes:
        return
    b = np.array(boxes, float)
    p, gone, paint = corners(b[:, :3], b[:, 3:6]), b[:, 6].astype(int), b[:, 7:10].astype(int)
    n, base = len(b), 8 * np.arange(len(b))[:, None]
    quads, which = [], []
    for q in range(6):
        there = (gone >> q & 1) == 0
        quads.append((base + SIDES[q])[there])
        which.append(paint[there, q // 2])
    lids = 0
    if FILM:  # what goes on upwards has a lid while the board cuts it
        there = (gone >> 5 & 1) == 1
        lids = int(there.sum())
        quads.append((base + SIDES[5])[there])
        which.append(np.full(lids, 3))
    used = [material(k, c, faded) for k, c in SCENE["colours"]]
    quads = np.concatenate(quads)
    o = add(scene, name, p.reshape(-1, 3), quads, used, np.concatenate(which), faded)
    if FILM:
        grow(o, np.repeat(b[:, 2], 8), np.repeat(b[:, 5], 8), np.arange(len(quads)) >= len(quads) - lids, 0)
    w = SETTINGS["edge"]
    if w <= 0:
        return
    # Each edge between two sides that are there, as a thin box.
    low, high, of, lid = [], [], [], []
    for (i, j), (q, r) in zip(EDGES, EDGE_SIDES):
        kinds = [(((gone >> q | gone >> r) & 1) == 0, False)]
        if FILM and 5 in (q, r):  # round a lid
            kinds.append(((gone >> 5 & 1 == 1) & (gone >> (q + r - 5) & 1 == 0), True))
        for there, is_lid in kinds:
            ends = np.stack([p[there, i], p[there, j]])
            low.append(ends.min(0) - w)
            high.append(ends.max(0) + w)
            of.append(np.flatnonzero(there))
            lid.append(np.full(there.sum(), is_lid))
    low, high = np.concatenate(low), np.concatenate(high)
    low[:, 1], high[:, 1] = -high[:, 1], -low[:, 1].copy()  # `corners` turns y round again
    line = corners(low, high)
    quads = (8 * np.arange(len(line))[:, None, None] + SIDES[None]).reshape(-1, 4)
    o = add(scene, name + " edges", line.reshape(-1, 3), quads, [material("edge", SCENE["ink"], faded, flat=True)], None, faded)
    if FILM:
        of = b[np.concatenate(of)]
        grow(o, np.repeat(of[:, 2], 8), np.repeat(of[:, 5], 8), np.repeat(np.concatenate(lid), 6), w)


def add_board(scene):
    names = sorted({t[2] for t in SCENE["tiles"]})
    if FILM:
        return add_boards(scene)
    t = np.array([[x + 0.04, y + 0.04, -0.06, x + 0.96, y + 0.96, 0] for x, y, _ in SCENE["tiles"]], float)
    quads = (8 * np.arange(len(t))[:, None, None] + SIDES[None]).reshape(-1, 4)
    add(scene, "board", corners(t[:, :3], t[:, 3:]).reshape(-1, 3), quads, [material("tile " + c, c) for c in names],
        np.repeat([names.index(c) for _, _, c in SCENE["tiles"]], 6))


def add_labels(scene):
    """The names of the states, |m> and |Y>, on their tops: the letter as text,
    the brackets as sides of their own, which not every font has."""
    if not SCENE["labels"]:
        return
    looks = {f: material("name", SCENE["ink"], f, flat=True) for f in {bool(s[5]) for s in SCENE["labels"]}}
    letters = {}
    for x, y, t, turn, letter, faded in SCENE["labels"]:
        look = looks[bool(faded)]
        if (letter, faded) not in letters:
            c = bpy.data.curves.new(f"name {letter}", "FONT")
            c.body, c.size, c.shear = letter, 0.27, 0.25
            c.align_x, c.align_y = "CENTER", "CENTER"
            c.materials.append(look)
            r, h, d = 0.012, 0.13, 0.06
            left, right = -0.15, 0.13
            points = [(left - r, -h, 0), (left + r, -h, 0), (left + r, h, 0), (left - r, h, 0),
                      (right - r, h, 0), (right + d - r, 0, 0), (right + d + r, 0, 0), (right + r, h, 0),
                      (right - r, -h, 0), (right + r, -h, 0)]
            m = bpy.data.meshes.new(f"brackets {letter}")
            m.from_pydata(points, [], [(0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 6, 5)])
            m.materials.append(look)
            letters[letter, faded] = (c, m)
        for data in letters[letter, faded]:
            o = bpy.data.objects.new(data.name, data)
            o.location, o.rotation_euler = (x, -y, t + 0.004 + max(0, SETTINGS["edge"])), (0, 0, turn)
            o.visible_shadow = False
            place(scene, o, faded)
            if FILM:
                show(o, next(f for f, front in film() if front > t - 1e-6))


def add_counter(scene, board):
    """The number of the step, beside the corner of the board that is most to
    the left, facing the viewer."""
    size, look = FILM["label"], material("step", "#636975", flat=True)
    right, x, y = scene.camera.matrix_world.to_3x3().col[0], *FILM["corner"]
    starts = film_steps()
    for i, start in enumerate(starts):
        c = bpy.data.curves.new(f"step {FILM['first'] + i}", "FONT")
        c.body, c.size, c.align_x, c.align_y = f"step {FILM['first'] + i}", size, "RIGHT", "CENTER"
        c.materials.append(look)
        o = bpy.data.objects.new(c.name, c)
        o.parent, o.rotation_euler = board, scene.camera.rotation_euler
        o.location = (x - 0.25 * right[0], -y - 0.25 * right[1], 0)
        o.visible_shadow = False
        scene.collection.objects.link(o)
        show(o, start, starts[i + 1] if i + 1 < len(starts) else None)


def add_camera(scene):
    """The viewer's: no perspective, the same way round."""
    from mathutils import Matrix, Vector
    v = SCENE["view"]
    cy, sy, cp, sp = math.cos(v["yaw"]), math.sin(v["yaw"]), math.cos(v["pitch"]), math.sin(v["pitch"])
    right, up, back = Vector((cy, -sy, 0)), Vector((-sy * sp, -cy * sp, cp)), Vector((-sy * cp, -cy * cp, -sp))
    x, y, t = v["middle"]
    far = 10 + 2 * v["size"]
    at = Vector((x, -y, t)) + right * v["u"] + up * v["v"] + back * far
    data = bpy.data.cameras.new("camera")
    data.type, data.ortho_scale, data.clip_end = "ORTHO", max(v["width"], v["height"]), 2 * far
    o = bpy.data.objects.new("camera", data)
    m = Matrix((right, up, back)).transposed().to_4x4()
    m.translation = at
    o.matrix_world = m
    scene.collection.objects.link(o)
    scene.camera = o
    # The light comes over the viewer's left shoulder.
    sun = bpy.data.lights.new("sun", "SUN")
    sun.energy, sun.angle = SETTINGS["sun"], math.radians(12)
    lamp = bpy.data.objects.new("sun", sun)
    way = (back * 0.55 - right * 0.45 + Vector((0, 0, 1.0))).normalized()
    lamp.rotation_euler = way.to_track_quat("Z", "Y").to_euler()
    lamp.location = at
    scene.collection.objects.link(lamp)


def settle(scene):
    world = bpy.data.worlds.new("light")
    scene.world = world
    nodes, links = nodes_of(world)
    sky = next((n for n in nodes if n.type == "BACKGROUND"), None)
    if sky is None:
        sky, out = nodes.new("ShaderNodeBackground"), nodes.new("ShaderNodeOutputWorld")
        links.new(sky.outputs[0], out.inputs[0])
    sky.inputs[0].default_value, sky.inputs[1].default_value = (1, 1, 1, 1), SETTINGS["ambient"]
    v, r = SCENE["view"], scene.render
    k = SCENE["pixels"] / max(v["width"], v["height"])
    r.resolution_x, r.resolution_y, r.resolution_percentage = max(4, round(v["width"] * k)), max(4, round(v["height"] * k)), 100
    r.engine, r.film_transparent = "CYCLES", True
    c = scene.cycles
    c.samples, c.use_denoising = SETTINGS["samples"], True
    # A line of sight goes through every faded side in its way.
    c.transparent_max_bounces, c.max_bounces = 1024, 4
    c.min_transparent_bounces = 1024  # none given up at random, which is grainy
    if FILM:  # the fast engine: there are hundreds of pictures
        names = {e.identifier for e in r.bl_rna.properties["engine"].enum_items}
        r.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in names else "BLENDER_EEVEE"
        scene.eevee.taa_render_samples = SETTINGS["samples"]
        r.resolution_x, r.resolution_y = r.resolution_x // 2 * 2, r.resolution_y // 2 * 2  # as films must be
        r.fps, r.use_persistent_data = FPS, True
        scene.frame_start, scene.frame_end = 1, frames()
        scene.frame_set(1)
    scene.view_settings.view_transform = "Standard"  # the colours as given
    r.image_settings.file_format, r.image_settings.color_mode = "PNG", "RGBA"


def build():
    if bpy.app.background:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene = bpy.context.scene
    else:  # beside what is open
        scene = bpy.data.scenes.new("volume")
        bpy.context.window.scene = scene
    board = add_board(scene)
    add_boxes(scene, "volume", [b[:10] for b in SCENE["boxes"] if not b[10]], False)
    add_boxes(scene, OTHERS, [b[:10] for b in SCENE["boxes"] if b[10]], True)
    add_labels(scene)
    add_camera(scene)
    if FILM:
        bpy.context.view_layer.update()
        add_counter(scene, board)
    settle(scene)
    return scene


scene = build()
if bpy.app.background:
    given = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    here = Path(__file__).resolve()
    png = Path(given[0] if given else here.with_suffix(".png")).resolve()
    blend = Path(given[1] if len(given) > 1 else png.with_suffix(".blend")).resolve()
    if FILM and not given:
        png = png.with_suffix(".mp4")
    scene.render.filepath = "//frames/" if FILM else str(png)
    bpy.ops.wm.save_as_mainfile(filepath=str(blend), compress=True)
    if FILM:
        shoot(scene, png)
    else:
        bpy.ops.render.render(write_still=True)
    print(f"Wrote {png} and {blend}")
