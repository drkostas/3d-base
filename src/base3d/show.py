"""A small software renderer for judging a 3D model from pictures, with numpy and nothing else.

Matplotlib's 3D axes sort whole polygons from back to front and then draw them, so faces that
overlap or pass through each other come out in the wrong order. A limb shows through a body, and a
model that is correct looks broken. A depth buffer decides for each pixel, which is the only way to
get that right.

The picture is the mesh itself, shaded by its own normals. Nothing is smoothed or simplified for
the picture, so if a part looks wrong here, the part is wrong (with one exception, the shading of
smooth surfaces, described at CREASE_DEG).
"""
from __future__ import annotations

import os
import struct
import threading
import zlib

import numpy as np
import trimesh

# How much of the light comes from the camera. This term keeps every view readable: a face you can
# see is a face that faces the camera, so it always receives some light. Without it, views from
# below and from behind come out close to black with a fixed key light.
HEADLIGHT = 0.60

# Smooth shading with real edges kept sharp.
#
# Shading with one normal per triangle makes every sphere look like a quilt of flat facets, even
# when the mesh is within a few microns of a true sphere (much less than one pixel, and much less
# than one printed layer). That reads as a modelling defect that does not exist. So the normal is
# interpolated across each triangle from its corners, but only where the surface is really smooth.
# A neighbouring face that turns more than CREASE_DEG away is on the other side of a real edge and
# is left out of the average, so box corners, cuts and seams stay crisp.
CREASE_DEG = 32.0


def look_at(eye, target, up=(0.0, 0.0, 1.0)):
    """A 4x4 view matrix for a camera at `eye` looking at `target`."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    f = target - eye
    f /= np.linalg.norm(f)
    u = np.asarray(up, float)
    s = np.cross(f, u)
    if np.linalg.norm(s) < 1e-9:  # looking straight along `up`
        s = np.cross(f, [0.0, 1.0, 0.0] if abs(f[1]) < 0.9 else [0.0, 0.0, 1.0])
    s /= np.linalg.norm(s)
    u = np.cross(s, f)
    M = np.eye(4)
    M[0, :3], M[1, :3], M[2, :3] = s, u, -f
    M[:3, 3] = -M[:3, :3] @ eye
    return M


def display_mesh(mesh, crease_deg=None):
    """The same mesh with per-vertex normals baked in, for viewers that shade from stored normals.

    A GLB exported by trimesh carries positions and colours but no normals, and a web viewer such as
    three.js then renders it unlit when smooth shading is on. These are the same crease-aware
    normals this renderer uses, so the viewer and the pictures agree. Vertices are split per corner
    and then merged back where position, normal and colour agree, so only real edges duplicate.
    """
    deg = CREASE_DEG if crease_deg is None else float(crease_deg)
    F = np.asarray(mesh.faces)
    cn = corner_normals(mesh, deg).reshape(-1, 3)
    V = np.asarray(mesh.vertices, float)[F].reshape(-1, 3)
    key = [np.round(V, 5), np.round(cn, 4)]
    kind = getattr(mesh.visual, "kind", None)
    colour = None
    if kind == "face":
        colour = np.repeat(np.asarray(mesh.visual.face_colors), 3, axis=0)
    elif kind == "vertex":
        colour = np.asarray(mesh.visual.vertex_colors)[F].reshape(-1, 4)
    if colour is not None:
        key.append(colour)
    key = np.hstack(key)
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    out = trimesh.Trimesh(V[first], inverse.reshape(-1, 3), process=False)
    out.vertex_normals = cn[first]
    if colour is not None:
        out.visual.vertex_colors = colour[first]
    return out


def corner_normals(mesh, crease_deg=CREASE_DEG, naive=False):
    """A normal for each corner of each face, shape (faces, 3, 3).

    For each corner, the normals of the faces at that vertex are averaged (weighted by area), but
    only those within `crease_deg` of THIS face. Comparing each face to the plain average of all
    faces at the vertex looks similar and is wrong at the rim of a cut, because there the average is
    pulled toward the cut's walls. A rim triangle is then smoothed as if it faced the light and
    shows as a bright spike that is not in the model.

    `naive=True` returns that wrong version. It is kept so a test can show the difference.

    The result is cached on the mesh, keyed by the angle and by the mesh's hash. The hash changes
    when the mesh is moved or rotated, so a transformed mesh is never shaded with stale normals.
    """
    if naive:
        n0 = np.asarray(mesh.face_normals, float)
        F0 = np.asarray(mesh.faces)
        vn = np.asarray(mesh.vertex_normals, float)[F0]
        fn3 = np.repeat(n0[:, None, :], 3, axis=1)
        dot = np.clip((vn * fn3).sum(axis=2), -1.0, 1.0)
        cn0 = np.where((dot < np.cos(np.radians(crease_deg)))[..., None], fn3, vn)
        ln0 = np.linalg.norm(cn0, axis=2, keepdims=True)
        return cn0 / np.where(ln0 < 1e-9, 1.0, ln0)
    key = "_base3d_corner_normals"
    ck = (round(float(crease_deg), 1), hash(mesh))
    got = getattr(mesh, key, None)
    if got is not None and got[0] == ck:
        return got[1]
    n = np.asarray(mesh.face_normals, float)
    F = np.asarray(mesh.faces)
    try:
        # Which faces touch each vertex. trimesh's `vertex_faces` raises on meshes with degenerate
        # faces, so it is built here directly: sort the (vertex, face) pairs by vertex and put each
        # vertex's faces in its own row, padded with -1.
        F_flat = F.ravel()
        f_of = np.repeat(np.arange(len(F)), 3)
        order = np.argsort(F_flat, kind="stable")
        vs, fs = F_flat[order], f_of[order]
        V = int(F.max()) + 1
        counts = np.bincount(vs, minlength=V)
        start = np.concatenate([[0], np.cumsum(counts)[:-1]])
        vf = np.full((V, int(counts.max())), -1, dtype=np.int64)
        vf[vs, np.arange(len(vs)) - start[vs]] = fs
        area = np.asarray(mesh.area_faces, float)
        cosc = np.cos(np.radians(crease_deg))
        cn = np.empty((len(F), 3, 3), float)
        # In blocks of faces, so memory stays bounded on large meshes (the full neighbour array for
        # a few hundred thousand faces is several gigabytes).
        step = max(1, int(4_000_000 // max(vf.shape[1] * 3, 1)))
        for a in range(0, len(F), step):
            b = min(a + step, len(F))
            nb = vf[F[a:b]]                             # (B, 3, max valence)
            valid = nb >= 0
            nbi = np.where(valid, nb, 0)
            nbn = n[nbi]                                # (B, 3, max valence, 3)
            d = np.einsum("fkmc,fc->fkm", nbn, n[a:b])
            w = area[nbi] * (valid & (d >= cosc))
            acc = np.einsum("fkmc,fkm->fkc", nbn, w)
            ln = np.linalg.norm(acc, axis=2, keepdims=True)
            flat = ln < 1e-9
            cn[a:b] = np.where(flat, np.repeat(n[a:b, None, :], 3, axis=1),
                               acc / np.where(flat, 1.0, ln))
    except Exception as e:  # noqa: BLE001
        # Say so. A silent fallback to flat shading would look like a faceted model.
        print(f"3d-base: smooth normals failed ({type(e).__name__}: {e}), this mesh is shaded flat")
        cn = np.repeat(n[:, None, :], 3, axis=1)
    try:
        setattr(mesh, key, (ck, cn))
    except Exception:  # noqa: BLE001
        pass
    return cn


def _clip_near(tri, col, shade, near):
    """The camera-space triangles in front of the plane `near` ahead of the camera, cut where they cross it."""
    ahead = -tri[:, :, 2] >= near
    k = ahead.sum(axis=1)
    if (k == 3).all():
        return tri, col, shade
    T, C, S = [tri[k == 3]], [col[k == 3]], [shade[k == 3]]
    for i in np.flatnonzero((k == 1) | (k == 2)):
        pts, sh = [], []
        for a in range(3):
            b = (a + 1) % 3
            if ahead[i, a]:
                pts.append(tri[i, a]); sh.append(shade[i, a])
            if ahead[i, a] != ahead[i, b]:
                za, zb = -tri[i, a, 2], -tri[i, b, 2]
                w = (near - za) / (zb - za)
                pts.append(tri[i, a] + w * (tri[i, b] - tri[i, a])); sh.append(shade[i, a] + w * (shade[i, b] - shade[i, a]))
        for j in range(1, len(pts) - 1):
            T.append(np.array([[pts[0], pts[j], pts[j + 1]]])); S.append(np.array([[sh[0], sh[j], sh[j + 1]]])); C.append(col[i:i + 1])
    return np.vstack(T), np.vstack(C), np.vstack(S)


def render(mesh, eye, target, size=(1400, 1000), fov=26.0, up=(0, 0, 1),
           light=(0.4, -0.7, 0.75), base=(0.94, 0.94, 0.91), bg=(1.0, 1.0, 1.0),
           face_colors=None, ao=0.35, headlight=None, naive_normals=False, backend=None):
    """Render one mesh with a depth buffer and return an RGB image (H, W, 3) of uint8.

    The light is a fixed key light, a soft light from the sky (+Z), and a headlight from the
    camera. The key light gives the shapes their form. The headlight keeps faces turned away from
    the key light readable, which matters for views from below and from behind. Measured without
    it, the model pixels in a view from below averaged about a fifth of full brightness.

    `face_colors` is an (F, 3) array of RGB values from 0 to 1, one colour per face. `headlight`
    overrides HEADLIGHT for this call. `ao` is accepted for compatibility and not used.

    `backend` is "cpu", "gpu" or "auto" (the default, or the BASE3D_RENDER environment variable when
    it is set). "auto" draws on the GPU when moderngl is installed (`pip install '3d-base[gpu]'`) and
    an OpenGL context opens, and on the CPU otherwise. Both paths project, light and colour the
    corners the same way, on the CPU, and differ only in who fills the triangles, so they give the
    same picture: the GPU picture differs from the CPU one by at most one level in a few pixels
    (float32 against float64) and in single pixels along edges that pass exactly through a pixel
    centre. "gpu" raises when no context opens.

    Timing on an M1 Max, a mesh of 499,680 faces at 900 by 1000 pixels, with the corner normals
    already cached on the mesh (they take 0.5 s once): 17.7 s on the CPU, 0.19 s on the GPU, and
    0.32 s for the first GPU picture of a process, which opens the context.
    """
    W, H = size
    which = _choose_backend(backend)
    V = np.asarray(mesh.vertices, float)
    F = np.asarray(mesh.faces)
    M = look_at(eye, target, up)
    cam = (M @ np.c_[V, np.ones(len(V))].T).T[:, :3]

    f = 1.0 / np.tan(np.radians(fov) / 2.0)

    n = np.asarray(mesh.face_normals, float)
    cn = corner_normals(mesh, CREASE_DEG, naive=naive_normals)
    L = np.asarray(light, float)
    L /= np.linalg.norm(L)
    lam = np.clip(cn @ L, 0, 1)
    sky = np.clip(cn[:, :, 2] * 0.5 + 0.5, 0, 1)
    # Read at call time, not as a default argument, so changing render.HEADLIGHT takes effect.
    k = HEADLIGHT if headlight is None else float(headlight)
    view = np.asarray(eye, float) - np.asarray(target, float)
    vn = float(np.linalg.norm(view))
    head = np.clip(cn @ (view / vn), 0, 1) if vn > 1e-9 else np.zeros((len(n), 3))
    shade = np.clip(0.14 + 0.46 * lam + 0.22 * sky + k * head, 0, 1.25)   # (F, 3), per corner
    if face_colors is None:
        col = np.tile(np.asarray(base, float), (len(F), 1))
    else:
        col = np.asarray(face_colors, float)
    col = np.clip(col, 0, 1)                    # colour is flat per face, only the light varies

    ctri, col, shade = _clip_near(cam[F], col, shade, 1e-3 * max(vn, 1e-9))
    z = -ctri[:, :, 2]
    tri = np.stack([(ctri[:, :, 0] * f / z) * (H / 2) + W / 2, (-ctri[:, :, 1] * f / z) * (H / 2) + H / 2, z], axis=2)
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    area2 = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
    keep = np.abs(area2) > 1e-9                 # skip faces seen exactly edge-on
    tri, col, area2, shade = tri[keep], col[keep], area2[keep], shade[keep]

    order = np.argsort(-tri[:, :, 2].min(axis=1))       # far to near
    if which != "cpu":
        try:
            got = _fill_gpu(tri[order], col[order], shade[order], area2[order] > 0, W, H, bg)
        except Exception as e:  # noqa: BLE001
            if which == "gpu":
                raise
            _gpu_failed(f"the GPU render failed ({type(e).__name__}: {e})")
            got = None
        if got is not None:
            return got
        if which == "gpu":
            raise RuntimeError(f"a {W} by {H} picture is larger than the GPU draws in one piece")

    img = np.tile(np.asarray(bg, float), (H, W, 1))
    depth = np.full((H, W), np.inf)
    for i in order:
        t, cc, sh = tri[i], col[i], shade[i]
        x0 = max(int(np.floor(t[:, 0].min())), 0)
        x1 = min(int(np.ceil(t[:, 0].max())) + 1, W)
        y0 = max(int(np.floor(t[:, 1].min())), 0)
        y1 = min(int(np.ceil(t[:, 1].max())) + 1, H)
        if x1 <= x0 or y1 <= y0:
            continue
        xs = np.arange(x0, x1) + 0.5
        ys = np.arange(y0, y1) + 0.5
        gx, gy = np.meshgrid(xs, ys)
        d = area2[i]
        w0 = ((t[1, 0] - t[0, 0]) * (gy - t[0, 1]) - (gx - t[0, 0]) * (t[1, 1] - t[0, 1])) / d
        w1 = ((gx - t[0, 0]) * (t[2, 1] - t[0, 1]) - (t[2, 0] - t[0, 0]) * (gy - t[0, 1])) / d
        inside = (w0 >= -1e-9) & (w1 >= -1e-9) & (w0 + w1 <= 1 + 1e-9)
        if not inside.any():
            continue
        # under perspective 1/depth is what varies evenly across the screen, not depth
        q = 1.0 / t[:, 2]
        zz = 1.0 / np.maximum(q[0] + w1 * (q[1] - q[0]) + w0 * (q[2] - q[0]), 1e-30)
        sub = depth[y0:y1, x0:x1]
        hit = inside & (zz < sub)
        if not hit.any():
            continue
        sub[hit] = zz[hit]
        # the same barycentric weights as the depth, so the light varies across the triangle
        ss = sh[0] + w1 * (sh[1] - sh[0]) + w0 * (sh[2] - sh[0])
        img[y0:y1, x0:x1][hit] = np.clip(cc[None, :] * ss[hit][:, None], 0, 1)
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


# The GPU path.
#
# The CPU path above projects every vertex to pixels, lights each corner and colours each face, and
# then fills the triangles one at a time in Python. Filling is where nearly all of its time goes, so
# only filling moves to the GPU: the same projected corners (x and y in pixels, depth along the view),
# the same per-corner light and the same per-face colour are uploaded with each corner its own vertex,
# and OpenGL fills them with a depth test. The positions are already in pixels, so nothing is
# perspective-divided on the GPU, and the light and 1/depth are interpolated across each triangle in
# screen space, as the CPU path does. There is no antialiasing on either path. Faces are drawn in the
# same far-to-near order.
# The colour is written as float32 and turned into 8 bits on the CPU, with the same rounding.

# Where a face folds away behind its neighbour (the bottom of a box seen from above, the far side of
# a box along its outline), the two share an edge, and a pixel centre on that edge is a tie in
# depth. The CPU path works in float64 at the exact pixel centre and finds the visible face a hair
# nearer. The GPU snaps corners to a sub-pixel grid first, so the two depths come out equal and the
# hidden face can win single pixels or a whole row of them. So a face turned away from the camera
# (by its winding, seen on screen) is pushed back by this much of the depth range, a few steps of a
# 24-bit depth buffer, which only decides ties: a back face that is really in front, such as the
# inside of a part seen through a cut, is nearer by far more than this.
_BACK_BIAS = 2e-6

_GL = {"pid": None, "ctx": None, "prog": None, "fbo": None, "size": None, "failed": None}
_GL_LOCK = threading.Lock()

_VERT = """
#version 330
in vec3 in_pos;
in float in_shade;
in vec3 in_col;
out float v_shade;
flat out vec3 v_col;
void main() {
    gl_Position = vec4(in_pos, 1.0);
    v_shade = in_shade;
    v_col = in_col;
}
"""

_FRAG = """
#version 330
in float v_shade;
flat in vec3 v_col;
out vec4 f_color;
void main() {
    f_color = vec4(clamp(v_col * v_shade, 0.0, 1.0), 1.0);
}
"""


def _choose_backend(backend):
    """"cpu", "gpu" or "auto", from the argument, else BASE3D_RENDER, else "auto"."""
    b = backend if backend is not None else os.environ.get("BASE3D_RENDER", "") or "auto"
    b = str(b).strip().lower()
    if b not in ("auto", "cpu", "gpu"):
        raise ValueError(f"the render backend is cpu, gpu or auto, not {b!r}")
    if b == "gpu" and not gpu_available():
        raise RuntimeError(f"a GPU render was asked for and no OpenGL context opens: {_GL['failed']}")
    return b


def _gpu_failed(why):
    """Remember that the GPU is not usable in this process, and say so once."""
    if _GL["failed"] is None:
        print(f"3d-base: {why}, rendering on the CPU")
    _GL["failed"] = why
    _GL["ctx"] = None


def _gl():
    """The process's OpenGL context and shader program, opened on first use. None when it cannot open."""
    pid = os.getpid()
    if _GL["pid"] != pid:                       # a forked child cannot use its parent's context
        _GL.update(pid=pid, ctx=None, prog=None, fbo=None, size=None, failed=None)
    if _GL["ctx"] is not None:
        return _GL["ctx"]
    if _GL["failed"] is not None:
        return None
    try:
        import moderngl
    except ImportError:
        _GL["failed"] = "moderngl is not installed (pip install '3d-base[gpu]')"
        return None
    try:
        ctx = moderngl.create_standalone_context()
        prog = ctx.program(vertex_shader=_VERT, fragment_shader=_FRAG)
    except Exception as e:  # noqa: BLE001
        _GL["failed"] = f"no OpenGL context ({type(e).__name__}: {e})"
        return None
    _GL.update(ctx=ctx, prog=prog)
    return ctx


def gpu_available():
    """Whether `render` can draw on the GPU in this process: moderngl is installed and a context opens."""
    with _GL_LOCK:
        return _gl() is not None


def _fill_gpu(tri, col, shade, back, W, H, bg):
    """Fill the projected triangles (far to near) on the GPU. None when the GPU cannot take this picture.

    `back` marks the faces wound clockwise on screen, which face away from the camera.
    """
    with _GL_LOCK:
        ctx = _gl()
        if ctx is None:
            return None
        limit = int(ctx.info.get("GL_MAX_VIEWPORT_DIMS", (0, 0))[0] or 0)
        limit = min(limit, int(ctx.info.get("GL_MAX_TEXTURE_SIZE", 0) or 0))
        if W > limit or H > limit:
            return None                         # larger than the GPU can draw in one piece
        out = np.empty((H, W, 3), np.float64)
        out[:] = np.asarray(bg, float)
        if len(tri):
            z = -1.0 / tri[:, :, 2]             # what varies evenly across the screen, nearer is less
            z0, z1 = float(z.min()), float(z.max())
            span = max(z1 - z0, 1e-12)
            v = np.empty((len(tri), 3, 7), np.float32)
            v[:, :, 0] = tri[:, :, 0] * (2.0 / W) - 1.0
            v[:, :, 1] = 1.0 - tri[:, :, 1] * (2.0 / H)
            v[:, :, 2] = (z - z0) / span * 1.8 - 0.9      # inside the depth range, never clipped
            v[back, :, 2] += _BACK_BIAS
            v[:, :, 3] = shade
            v[:, :, 4:7] = col[:, None, :]
            with ctx:
                if _GL["size"] != (W, H):
                    for old in _GL["fbo"] or ():
                        old.release()
                    colour = ctx.texture((W, H), 4, dtype="f4")
                    depth = ctx.depth_renderbuffer((W, H))
                    fb = ctx.framebuffer(color_attachments=[colour], depth_attachment=depth)
                    _GL["fbo"] = (fb, colour, depth)
                    _GL["size"] = (W, H)
                fbo = _GL["fbo"][0]
                vbo = ctx.buffer(v.tobytes())
                try:
                    vao = ctx.vertex_array(_GL["prog"], [(vbo, "3f 1f 3f", "in_pos", "in_shade", "in_col")])
                    try:
                        fbo.use()
                        ctx.viewport = (0, 0, W, H)
                        ctx.enable_only(ctx.DEPTH_TEST)
                        ctx.depth_func = "<="          # an exact tie goes to the face drawn later, the nearer
                        fbo.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
                        vao.render(ctx.TRIANGLES)
                        raw = fbo.read(components=4, dtype="f4")
                    finally:
                        vao.release()
                finally:
                    vbo.release()
            got = np.frombuffer(raw, np.float32).reshape(H, W, 4)[::-1]
            hit = got[:, :, 3] > 0.5
            out[hit] = got[hit][:, :3]
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


def frame_on(mesh, azim, elev, pad=1.33):
    """(eye, target) that puts the whole mesh in frame from a direction in degrees.

    `azim` turns around +Z starting from +X, and `elev` is the angle above the XY plane. With the
    default `pad`, the ball round the mesh fits the height of a picture at `render`'s default `fov`.
    """
    c = mesh.bounds.mean(axis=0)
    r = float(np.linalg.norm(mesh.bounds[1] - mesh.bounds[0])) / 2.0
    a, e = np.radians(azim), np.radians(elev)
    d = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    return c + d * r * 3.4 * pad, c


def tile(images, cols=None, gap=16, bg=255, titles=None, title_h=0):
    """Lay out images of equal size in a grid. `bg` is one grey value or an RGB tuple, and `title_h` leaves that many pixels above each one."""
    cols = cols or len(images)
    rows = int(np.ceil(len(images) / cols))
    h, w = images[0].shape[:2]
    out = np.full((rows * (h + title_h) + (rows + 1) * gap,
                   cols * w + (cols + 1) * gap, 3), bg, np.uint8)
    for i, im in enumerate(images):
        r, c = divmod(i, cols)
        y = gap + r * (h + title_h + gap) + title_h
        x = gap + c * (w + gap)
        out[y:y + h, x:x + w] = im
    return out


VIEWS = {
    "front": (-90, 10), "back": (90, 10), "left": (180, 10), "right": (0, 10),
    "top": (-90, 89), "below": (-90, -60), "front-right": (-45, 25), "back-left": (135, 25),
}


SHEET_BG = (0.83, 0.85, 0.88)


def sheet(mesh, views=("front", "right", "back", "left", "top", "below"), size=(600, 450), cols=3, **kw):
    """Render the mesh from several named views (see VIEWS) and lay them out in a grid.

    The background is a light grey (SHEET_BG) unless `bg` is given, because the brightest faces of a
    light model are drawn close to white and would disappear against a white background.
    """
    kw.setdefault("bg", SHEET_BG)
    imgs = []
    for v in views:
        azim, elev = VIEWS[v] if isinstance(v, str) else v
        eye, target = frame_on(mesh, azim, elev)
        imgs.append(render(mesh, eye, target, size=size, **kw))
    return tile(imgs, cols=cols, bg=tuple(int(255 * c) for c in kw["bg"]))


def save_png(img, path):
    """Write an (H, W, 3) uint8 image as PNG with the standard library only."""
    img = np.ascontiguousarray(img, dtype=np.uint8)
    h, w = img.shape[:2]
    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))
    with open(path, "wb") as f:
        f.write(png)


# The name used before this was a package.
_corner_normals = corner_normals


def caption(text, width, size=28, floor=12, pad=14, gap=6, bg=(20, 20, 20), fg=(226, 232, 238),
            font=None):
    """A caption drawn into an image `width` wide, as an RGB array to stack with pictures.

    The words are wrapped into lines that fit the width at `size`, so a long caption makes the band
    taller instead of the type smaller, and every caption on a sheet reads at one size. Only a
    single word wider than the band shrinks the type, down to `floor`, and a word that does not fit
    even then raises, because a caption that is written and not visible is the same fault as a
    number printed to a log. `font` is a path to a TrueType file; without one, Pillow's own face is
    used. Needs Pillow (`pip install '3d-base[captions]'`).
    """
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError as e:
        raise ImportError("caption needs Pillow: pip install '3d-base[captions]'") from e
    words = text.split()
    if not words:
        raise ValueError("an empty caption")

    def face(pt):
        if font:
            try:
                return ImageFont.truetype(font, pt)
            except OSError:
                pass
        try:
            return ImageFont.load_default(size=pt)
        except TypeError:                       # an older Pillow, one size only
            return ImageFont.load_default()

    probe = ImageDraw.Draw(Image.new("RGB", (8, 8)))
    room = width - 2 * pad
    pt = size
    while True:
        f = face(pt)
        widest = max(probe.textlength(w, font=f) for w in words)
        if widest <= room or pt <= floor:
            break
        pt -= 1
    if widest > room:
        raise ValueError(f"a word of {text!r} does not fit {width} px even at {floor} pt")
    lines, line = [], ""
    for w in words:
        trial = (line + " " + w).strip()
        if probe.textlength(trial, font=f) <= room:
            line = trial
        else:
            lines.append(line)
            line = w
    lines.append(line)
    try:
        ascent, descent = f.getmetrics()
    except Exception:
        ascent, descent = pt, pt // 4
    line_h = ascent + descent + gap
    height = pad + len(lines) * line_h - gap
    im = Image.new("RGB", (width, height), tuple(bg))
    draw = ImageDraw.Draw(im)
    y = pad // 2
    for ln in lines:
        draw.text((pad, y), ln, font=f, fill=tuple(fg))
        y += line_h
    out = np.asarray(im)
    if int(out.max()) <= max(bg) + 10:
        raise ValueError(f"the caption drew no pixels: {text!r}")
    return out


CUT = (0.20, 0.55, 0.62)
THIN, SHORT, THICK = (0.86, 0.22, 0.20), (0.95, 0.60, 0.18), (0.80, 0.80, 0.77)


def sections(mesh, axes=None, bar_mm=0.8, one_line_mm=0.45, n=6000, size=(420, 420), bg=(0.09, 0.10, 0.11)):
    """The part cut in half three ways, each half coloured by its wall thickness, as one image.

    Look at this before changing a part's geometry. The cuts are through the part's centre, across
    each of `axes` (by default the part's own principal directions, from surface points). The
    face of each cut is CUT blue, the walls are THIN red under `one_line_mm`, SHORT orange under
    `bar_mm` and THICK grey from there, read with `thickness.wall_thickness`. The camera looks
    straight at each cut face. Needs shapely and mapbox-earcut (`pip install '3d-base[sections]'`).
    """
    try:
        import networkx  # noqa: F401  (trimesh assembles the cut's polygons with it)
        import shapely  # noqa: F401  (and caps and triangulates with shapely and earcut or triangle)
    except ImportError as e:
        raise ImportError("sections needs shapely, networkx and a triangulator: pip install '3d-base[sections]'") from e
    from scipy.spatial import cKDTree
    from .mesh import surface_points
    from .thickness import face_thickness, wall_thickness
    pts, _nrm, mm = wall_thickness(mesh, n=n)
    ft = face_thickness(mesh, pts, mm)
    cols = np.where(ft[:, None] < one_line_mm, THIN, np.where(ft[:, None] < bar_mm, SHORT, THICK))
    P = np.asarray(surface_points(mesh, 6000), float)
    c = P.mean(axis=0)
    if axes is None:
        axes = np.linalg.svd(P - c, full_matrices=False)[2]
    axes = [np.asarray(a, float) / max(float(np.linalg.norm(a)), 1e-12) for a in axes]
    r = float(np.linalg.norm(np.asarray(mesh.vertices, float) - c, axis=1).max()) / np.sin(np.radians(34 / 2)) * 1.03
    tiles = []
    for a in axes:
        half = trimesh.intersections.slice_mesh_plane(mesh, a, c, cap=False)
        if half is None or not len(half.faces):
            continue
        fc = cols[cKDTree(mesh.triangles_center).query(half.triangles_center)[1]]
        face_v, face_f = cut_face(mesh, a, c)
        if len(face_f):
            t3 = face_v[face_f]
            away = np.cross(t3[:, 1] - t3[:, 0], t3[:, 2] - t3[:, 0]) @ a > 0
            face_f[away] = face_f[away][:, ::-1]          # facing the camera, which is on the -a side
            n0 = len(half.vertices)
            half = trimesh.Trimesh(np.vstack([half.vertices, face_v]), np.vstack([half.faces, face_f + n0]),
                                   process=False)
            fc = np.vstack([fc, np.tile(CUT, (len(face_f), 1))])
        up = (0.0, 0.0, 1.0) if abs(float(a[2])) < 0.9 else (0.0, 1.0, 0.0)
        tiles.append(render(half, c - a * r, c, size=size, fov=34, up=up, face_colors=fc, bg=bg))
    return tile(tiles, cols=len(tiles), gap=8, bg=20)


def cut_face(mesh, normal, origin, min_area=0.5):
    """The face of a cut through `mesh` at the plane, as (vertices, faces) in 3D: every polygon of the
    cut's outline with its holes, triangulated, polygons under `min_area` left out.

    trimesh's own capping of a cut (`slice_mesh_plane(cap=True)`) comes back open when the outline
    carries a zero-area loop, which a mesh with grazing seams can, and the picture then shows a cut
    through a hollow part as a solid disc. Drawn from the outline's full polygons, a hole stays a hole.
    """
    sec = mesh.section(plane_origin=origin, plane_normal=normal)
    if sec is None:
        return np.zeros((0, 3)), np.zeros((0, 3), int)
    planar, back = sec.to_planar()
    V, F = [], []
    for poly in planar.polygons_full:
        if poly.area < min_area:
            continue
        v2, f = trimesh.creation.triangulate_polygon(poly)
        v3 = trimesh.transform_points(np.c_[v2, np.zeros(len(v2))], back)
        F.append(np.asarray(f, int) + sum(len(x) for x in V))
        V.append(v3)
    if not V:
        return np.zeros((0, 3)), np.zeros((0, 3), int)
    return np.vstack(V), np.vstack(F)
