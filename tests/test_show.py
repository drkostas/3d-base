import struct
import zlib

import numpy as np
import pytest
import trimesh

from base3d import show as R


def box_at(x, size=1.0):
    b = trimesh.creation.box(extents=(size, size, size))
    b.apply_translation((x, 0, 0))
    return b


def test_image_shape_background_and_object():
    m = trimesh.creation.icosphere(subdivisions=3)
    eye, target = R.frame_on(m, -90, 10)
    img = R.render(m, eye, target, size=(80, 60), bg=(0, 0, 0))
    assert img.shape == (60, 80, 3) and img.dtype == np.uint8
    assert (img[0, 0] == 0).all()                         # corner is background
    assert (img[30, 40] > 0).all()                        # centre is the sphere


def test_nearer_object_hides_farther_one():
    red, blue = box_at(0), box_at(0)
    blue.apply_translation((0, 3, 0))                     # behind red, seen from -Y
    both = trimesh.util.concatenate([red, blue])
    colors = np.vstack([np.tile([1, 0, 0], (len(red.faces), 1)), np.tile([0, 0, 1], (len(blue.faces), 1))])
    img = R.render(both, eye=(0, -10, 0), target=(0, 0, 0), size=(60, 60), face_colors=colors)
    px = img[30, 30].astype(int)
    assert px[0] > 0 and px[2] == 0                        # red in front, no blue showing through
    # and the far box alone, from the other side, is blue
    img2 = R.render(both, eye=(0, 13, 0), target=(0, 3, 0), size=(60, 60), face_colors=colors)
    assert img2[30, 30, 2] > 0 and img2[30, 30, 0] == 0


def test_headlight_keeps_a_view_from_below_readable():
    m = trimesh.creation.icosphere(subdivisions=3)
    eye, target = R.frame_on(m, -90, -80)
    with_head = R.render(m, eye, target, size=(60, 60))
    without = R.render(m, eye, target, size=(60, 60), headlight=0)
    mask = (with_head < 255).any(axis=2)
    assert with_head[mask].mean() > without[mask].mean() + 40
    old = R.HEADLIGHT
    try:
        R.HEADLIGHT = 0                                   # the module knob is read at call time
        assert (R.render(m, eye, target, size=(60, 60)) == without).all()
    finally:
        R.HEADLIGHT = old


def test_sphere_is_smooth_and_box_edges_stay_sharp():
    s = trimesh.creation.icosphere(subdivisions=2)
    cn = R.corner_normals(s)
    fn = np.repeat(s.face_normals[:, None, :], 3, axis=1)
    assert np.abs(cn - fn).max() > 0.05                   # corners differ from the flat normal
    b = trimesh.creation.box()
    cb = R.corner_normals(b)
    assert np.allclose(cb, np.repeat(b.face_normals[:, None, :], 3, axis=1), atol=1e-9)


def rim():
    """A vertex on an edge: a flat fan on top, and one narrow wall face below the edge."""
    ang = np.linspace(0, np.pi, 7)
    pts = [(0, 0, 0)] + [(np.cos(t), np.sin(t), 0) for t in ang] + [(0.3, 0, -1), (-0.3, 0, -1)]
    faces = [(0, i, i + 1) for i in range(1, 7)] + [(0, 9, 8)]
    return trimesh.Trimesh(pts, faces, process=False)


def test_the_wall_does_not_bend_the_top_surface_at_a_rim():
    m = rim()
    assert np.allclose(m.face_normals[:6], (0, 0, 1)) and np.allclose(np.abs(m.face_normals[6]), (0, 1, 0))
    good = R.corner_normals(m)[0, 0]
    naive = R.corner_normals(m, naive=True)[0, 0]
    assert np.allclose(good, (0, 0, 1))
    assert naive[2] < 0.999                               # pulled toward the wall: a false highlight


def test_cached_normals_follow_a_rotation():
    b = trimesh.creation.box()
    before = R.corner_normals(b).copy()
    b.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, (1, 0, 0)))
    after = R.corner_normals(b)
    assert not np.allclose(before, after)
    assert np.allclose(after, np.repeat(b.face_normals[:, None, :], 3, axis=1), atol=1e-9)
    assert R._corner_normals is R.corner_normals


def test_display_mesh_carries_normals_and_merges_smooth_vertices():
    s = trimesh.creation.icosphere(subdivisions=2)
    d = R.display_mesh(s)
    assert len(d.vertices) == len(s.vertices)             # smooth everywhere, nothing split
    b = R.display_mesh(trimesh.creation.box())
    assert len(b.vertices) == 24                          # every box corner splits into 3


def test_tile_and_sheet():
    a = np.zeros((10, 20, 3), np.uint8)
    out = R.tile([a, a, a], cols=2, gap=2)
    assert out.shape == (2 * 10 + 3 * 2, 2 * 20 + 3 * 2, 3)
    s = R.sheet(trimesh.creation.box(), views=("front", "top"), size=(30, 20), cols=2)
    assert s.shape == (20 + 2 * 16, 2 * 30 + 3 * 16, 3)
    assert tuple(s[0, 0]) == tuple(int(255 * c) for c in R.SHEET_BG)  # grey, so white faces stay visible
    with pytest.raises(KeyError):
        R.sheet(trimesh.creation.box(), views=("nowhere",))


def test_png_is_valid(tmp_path):
    img = np.zeros((3, 4, 3), np.uint8)
    img[1, 2] = (10, 20, 30)
    p = tmp_path / "x.png"
    R.save_png(img, p)
    data = p.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    w, h = struct.unpack(">II", data[16:24])
    assert (w, h) == (4, 3)
    idat_len = struct.unpack(">I", data[33:37])[0]
    raw = zlib.decompress(data[41:41 + idat_len])
    row = raw[1 * 13 + 1:(1 * 13) + 13]
    assert row[6:9] == bytes((10, 20, 30))


def test_a_caption_wraps_instead_of_shrinking():
    import pytest
    from base3d.show import caption
    one = caption("a short caption", 600)
    many = caption("a caption long enough that it cannot sit on one line of a band this wide, "
                   "which must wrap into lines rather than shrink the type", 600)
    assert one.shape[1] == many.shape[1] == 600 and one.shape[2] == 3
    assert many.shape[0] >= 2 * one.shape[0] - 14          # more lines, the same type size
    assert int(one.max()) > 100 and int(many.max()) > 100  # something was drawn
    with pytest.raises(ValueError):
        caption("a" * 200, 80)                             # one word wider than the band


def test_sections_cut_a_part_three_ways_and_show_the_cut_face():
    from base3d.show import sections, CUT
    box = trimesh.creation.box(extents=(20, 12, 6))
    img = sections(box, size=(120, 120))
    assert 120 <= img.shape[0] <= 140 and 3 * 120 <= img.shape[1] <= 3 * 120 + 5 * 8 and img.shape[2] == 3
    cut = (np.array(CUT) * 255).astype(int)
    near = np.all(np.abs(img.astype(int) - cut) < 40, axis=2)
    assert near.sum() > 500                          # the cut face is drawn in its colour


def test_the_command_line_writes_the_sections(tmp_path, capsys):
    from base3d.cli import main
    p = tmp_path / "box.stl"
    trimesh.creation.box(extents=(20, 12, 6)).export(p)
    out = tmp_path / "s.png"
    assert main(["sections", str(p), "-o", str(out)]) == 0 and out.exists()


def test_the_cut_face_of_a_tube_is_a_ring():
    from base3d.show import cut_face
    profile = np.array([[9.0, 0.0], [10.0, 0.0], [10.0, 10.0], [9.0, 10.0], [9.0, 0.0]])
    tube = trimesh.creation.revolve(profile, sections=96)
    if tube.volume < 0:
        tube.invert()
    v, f = cut_face(tube, [0, 0, 1.0], [0, 0, 5.0])
    area = trimesh.Trimesh(v, f, process=False).area
    assert abs(area - np.pi * (100 - 81)) < 1.0            # the ring, with its hole kept


BACKENDS = ["cpu", pytest.param("gpu", marks=pytest.mark.skipif(not R.gpu_available(), reason="no OpenGL context"))]


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_part_under_a_large_flat_plate_does_not_show_through(backend):
    plate = trimesh.creation.box(extents=(100, 100, 2))
    under = trimesh.creation.box(extents=(60, 60, 4)).subdivide().subdivide()
    under.apply_translation((0, 0, -4))                 # 1 mm of air between them
    both = trimesh.util.concatenate([plate, under])
    fc = np.vstack([np.tile([0.8, 0.8, 0.75], (len(plate.faces), 1)), np.tile([0.9, 0.1, 0.1], (len(under.faces), 1))])
    for azim, elev, seen in ((-90, 40, False), (-90, -40, True)):
        img = R.render(both, *R.frame_on(both, azim, elev), size=(280, 200), face_colors=fc, backend=backend).astype(int)
        assert ((img[..., 0] - img[..., 1]) > 60).any() == seen


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_camera_inside_a_part_sees_the_wall_a_ray_meets(backend):
    room = trimesh.creation.box(extents=(100, 60, 60))
    side = np.unique(room.face_normals.round(), axis=0, return_inverse=True)[1].ravel()
    fc = np.array([(.9, .1, .1), (.1, .2, .9), (.1, .7, .1), (.9, .8, .1), (.1, .8, .8), (.8, .1, .8)])[side]
    W, H, f = 84, 60, 1 / np.tan(np.radians(13))
    gx, gy = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    for eye, target in (((-40, 0, 0), (0, 0, 0)), ((-40, 10, 5), (20, -20, -10)), ((-120, 3, 2), (0, 3, 2))):
        ray = np.stack([(gx - W / 2) / (H / 2) / f, (H / 2 - gy) / (H / 2) / f, -np.ones_like(gx)], -1).reshape(-1, 3)
        ray = ray @ R.look_at(eye, target)[:3, :3]
        hit = room.ray.intersects_first(np.tile(np.array(eye, float), (len(ray), 1)), ray)
        want = np.where(hit[:, None] >= 0, fc[hit], 0.0)
        got = R.render(room, eye, target, size=(W, H), face_colors=fc, bg=(0, 0, 0), backend=backend).reshape(-1, 3) / 255
        hue = lambda c: c / np.maximum(np.linalg.norm(c, axis=1), 1e-9)[:, None]  # noqa: E731
        assert (np.linalg.norm(hue(got) - hue(want), axis=1) > 0.15).mean() < 0.02


def _runs_off(img, bg):
    far = np.abs(img.astype(float) - np.array(bg) * 255).max(axis=2) > 14
    return bool(far[0].any() or far[-1].any() or far[:, 0].any() or far[:, -1].any())


def test_the_whole_part_is_in_the_picture():
    rod = trimesh.creation.cylinder(radius=2, height=100, sections=24)
    for m in (rod, trimesh.creation.box(extents=(50, 50, 50))):
        for view in ("front", "right", "front-right"):
            assert not _runs_off(R.render(m, *R.frame_on(m, *R.VIEWS[view]), size=(280, 200), bg=R.SHEET_BG), R.SHEET_BG)


def test_each_cut_is_whole_and_its_face_is_lit():
    bar = trimesh.creation.box(extents=(60, 12, 12))
    bg = (0.09, 0.10, 0.11)
    img = R.sections(bar, axes=np.eye(3), size=(150, 150), bg=bg)
    for i in range(3):
        cut = img[8:158, 8 + i * 158:158 + i * 158]
        assert not _runs_off(cut, bg)
        middle = cut[75, 75].astype(float) / 255
        assert middle.max() > 0.4 and middle[2] > middle[0] * 2      # the cut's blue, and not a dark one


def test_looking_along_an_up_of_y_draws_the_part():
    img = R.render(trimesh.creation.box(), (0, 6, 0), (0, 0, 0), size=(40, 40), up=(0, 1, 0))
    assert (img != 255).any()


def test_display_mesh_keeps_the_colours():
    red = trimesh.creation.box()
    red.visual.face_colors = [255, 0, 0, 255]
    assert (R.display_mesh(red).visual.vertex_colors[:, :3] == (255, 0, 0)).all()
    m = trimesh.creation.icosphere(subdivisions=1)
    m.visual.face_colors = np.where(np.arange(len(m.faces))[:, None] % 2, [255, 0, 0, 255], [0, 0, 255, 255])
    out = R.display_mesh(m)
    assert (out.visual.vertex_colors[out.faces] == m.visual.face_colors[:, None]).all()


def test_the_command_line_takes_one_angle_and_says_what_is_wrong(tmp_path, capsys, monkeypatch):
    from base3d import cli
    f = tmp_path / "box.stl"
    trimesh.creation.box().export(f)
    asked = []
    monkeypatch.setattr(cli, "frame_on", lambda m, azim, elev: asked.append((azim, elev)) or R.frame_on(m, azim, elev))
    out = str(tmp_path / "o.png")
    assert cli.main(["render", str(f), "-o", out, "--size", "40x30", "--azim", "90"]) == 0
    assert cli.main(["render", str(f), "-o", out, "--size", "40x30", "--elev", "-60"]) == 0
    assert asked == [(90, 25), (-45, -60)]
    for bad in (["--view", "sideways"], ["--size", "big"]):
        with pytest.raises(SystemExit) as e:
            cli.main(["render", str(f), "-o", out, *bad])
        assert e.value.code == 2
    with pytest.raises(SystemExit) as e:
        cli.main(["check", str(tmp_path / "none.stl")])
    assert e.value.code == 2 and "no file at" in capsys.readouterr().err
