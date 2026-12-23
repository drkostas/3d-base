# Changelog

## 0.8.0

Wrong answers and wrong pictures, each with a test that fails on 0.7.0.

- **A hidden part no longer shows through a large flat face.** `render` interpolated depth evenly across the screen. Under perspective it is 1/depth that varies evenly, so a part lying close under a large plate was drawn on top of it. Both the CPU and the GPU path are fixed.
- **A camera inside a part shows the wall in front of it.** Triangles that reach behind the camera are now cut at a plane just ahead of it.
- `frame_on` keeps a whole part in a picture that is wider than tall. A long upright part lost both ends before. `pad` is now 1.33 by default, so parts are drawn a little smaller. `sections` also fits each half, and its cut faces are always lit.
- `mesh.inside` is right on a part with a shallow hollow drawn with many faces, and on a part with a zero-area face. trimesh called the first one convex, and the second put every point outside.
- `mesh.load_clean` keeps a zero-area face that closes the mesh, and joins the vertices of a file that stores a normal for each of them (a GLB with sharp edges). Both kinds of good file read as open.
- `mesh.voids`, `mesh.report` and `mesh.sound` name a sealed void only for a closed piece inside another piece. An open part could be given one, depending on where it lay. A part written inside out is now called that, with `inside_out` in the report, and `3d-base check` exits 1 on it.
- `mesh.as_written` calls a piece loose when it is free to move, such as a ring round a rod or a ball in a sealed box. It looked only at whether the middle of the piece was in the part. A piece that passes through the part, or is joined to it by another piece, is not loose.
- `mesh.remanifold` keeps the shape of a mesh just over its face limit. It passed the share of faces to keep where the simplifier takes the share to remove, so a mesh of 25,088 faces was reduced to almost nothing.
- `thickness.thin_spots` and `print_thin_spots` report a thin wall on a large part as one place. Its samples lay further apart than `group_mm`, so it came out as many places too small to count, and `mesh.sound` missed it. `size_mm` is now the true largest distance, whatever the heading of the part.
- A wall drawn at exactly the smallest printable size is no longer reported as under it.
- `display_mesh` keeps face and vertex colours. `look_at` works along an `up` of +Y.
- The command line takes `--azim` or `--elev` alone, and says what is wrong with an unknown view, a bad `--size` or a missing file.

## 0.7.0

- `mesh.inside(mesh, points)` says which points lie inside a closed mesh, with the same answer as `Trimesh.contains` and bounded memory. Without the optional embree engine, `contains` holds every ray against every candidate triangle at once, so its memory grows with the points times the faces, and 67,884 points against a 6,366-face convex hull took more than 12 GB in one call. `inside` tests a convex mesh against its face planes (a point is inside when it is on the inner side of every plane), and calls `contains` on a batch of points at a time for any other mesh. Both paths are exact and test every point. `mesh.inside_path(mesh)` says which path a mesh takes, and `batch` sets how many point-by-face entries one batch holds (2,000,000 by default, 16 MB). The same 67,884 points against a hull of 6,400 faces now take under 300 MB.

## 0.6.1

- **`base3d.__version__` can no longer fall behind the release.** It was written by hand beside the version in pyproject.toml, and the two had drifted apart before (it said 0.2.0 until 0.5.0). `__version__` now reads the version from the installed package's metadata with `importlib.metadata`, so pyproject.toml is the only place the version is written. A source tree that was never installed reads `0+unknown`. An editable install keeps the version it had when it was installed, so run `pip install -e .` again after changing the version. A new test checks that `__version__` matches pyproject.toml.

## 0.6.0

- `render` can fill the triangles on the GPU. Install `3d-base[gpu]` (moderngl), and `render`, `sheet` and `sections` draw on the GPU whenever an OpenGL context opens, and on the CPU as before when moderngl is missing or no context opens (a CI runner with no GPU, for one). The projection, the crease-aware corner normals, the light and the colours are still worked out on the CPU, so the two paths give the same picture. Over the tests (a sphere, a box with sharp edges and two coloured parts passing through each other, from four views each) the mean difference is at most 0.002 levels of 255, a pixel off by more than one level is rare (a few along an outline that passes exactly through a pixel centre), and the outlines overlap with an IoU of at least 0.9999.
- `BASE3D_RENDER=cpu|gpu|auto` (default `auto`) or `render(..., backend=...)` chooses the path. `cpu` gives exactly the pixels of earlier releases, and `gpu` raises when no context opens. `base3d.show.gpu_available()` says whether the GPU can be used. The context is opened once per process.
- On an M1 Max, a mesh of 499,680 faces at 900 by 1000 pixels renders in 17.7 s on the CPU and in 0.19 s on the GPU (0.32 s for the first picture of a process, which opens the context), with the corner normals already cached on the mesh (0.5 s once). The two pictures of that mesh differ by at most one level of 255 in any pixel.
- `base3d.__version__` reads 0.6.0.

## 0.5.0

- `base3d.Nozzle(diameter, layer)` holds the nozzle a part is printed with and gives its smallest sizes as counts of lines and layers: `wall` (two lines), `plate` (two layers), `lines(n)`, `layers(n)` and `line_width` (a slicer's default line, 1.05 times the diameter). `thickness.print_thin_spots` takes `nozzle=` for both bars, `LINE_MM` and `LAYER_MM` are the default nozzle's, and `3d-base thickness --printed --nozzle D --layer H` checks for another nozzle.
- `base3d.__version__` reads 0.5.0. It had stayed at 0.2.0 since that release, so `3d-base --version` named the wrong version.

## 0.4.0

- `mesh.remanifold(mesh)` rebuilds a mesh as one simple solid on a voxel grid, to shed the seam tunnels and near-coincident-sheet slivers a boolean leaves: a watertight mesh with a handle (its Euler number is not 2), or a wall thinner than any line where two surfaces meet at a grazing angle, which a slicer cannot print. The mesh is turned into filled voxels, a closing pass fills the sub-pitch tunnels and the thin grooves a surface would read as handles, the surface is taken from the voxels and smoothed, and it is decimated first so voxelising a high-resolution mesh stays cheap. A hole wider than the grid pitch is kept. Needs `scipy`, `scikit-image` and `fast-simplification`.

## 0.3.3

- `solid_from_skin` takes a face as hidden only by a face more than `skin` (0.5 mm) nearer the centre along its ray. Nearer than that is a fold or a second copy of the surface, the kind a boolean or a vertex displacement leaves, not a wall: a cap whose seams were pressed in by half a millimetre had folded its inner skin over itself at the front, a patch of the inner surface stayed behind the fold, and the fan from its edge ran as a sheet through the solid.

## 0.3.2

- `solid_from_skin` takes `keep`, a mask of faces that stay whatever they face: a part the centre sees through the opening, such as the underside of a cap's bill, which faces the centre from outside the shell and was taken for inner surface, with the air under it fanned solid.
- `solid_from_skin` finds what the centre sees by binning the triangles on a cube map of directions from it and testing each ray only against its own cell. Cast through the mesh's own tree, every ray from the middle of a shell was tested against thousands of triangles, and a shell of 70k faces took minutes and more than 8 GB; it now takes a second and under 1 GB.

## 0.3.1

- `solid_from_skin` takes the inner surface as what a ray from the centre meets first, among the faces that point toward it, and no longer takes `reach`. A brim's top is kept because the shell stands between it and the centre, not because it lies far out. A reach that cut across the inner surface left the part beyond the cut in place under a floor fanned above it, with the shell's own thin wall there, on a cap whose inside sits further from the centre round the ears than at the top.
- `solid_from_skin` winds the fan with the skin: each fan triangle runs its boundary edge the other way from the face that owns it. The edges were sorted before they were chained into loops, which lost their direction, so any fan that was not flat faced the wrong way, and the solid read with the wrong volume and could not be cut cleanly.
- `solid_from_skin` removes, with the inner surface, any island of faces inside it that the centre cannot see (the side of a groove hidden by its lip); fanned on its own, an island would have become a sealed pocket.
- The skill says that nothing prints at one line: a thickness that runs down to one line at an edge is changed at the thin end, never offered as a choice.
- `solid_from_skin` takes the inner surface as the largest connected region of candidate faces by area, not the region of the face nearest the centre, which could be a stray pair of faces.

## 0.3.0

- `show.sections` draws each cut face from the cut's outline (`show.cut_face`), so a hole in the part stays a hole in the picture. trimesh's own capping came back open on a mesh whose outline carried a zero-area loop and drew a hollow part as a solid disc.
- `mesh.solid_from_skin(mesh, centre, reach)` makes a hollow part solid by removing its inner surface and closing the skin, so a cavity cut afterwards is the only inside it has. Filling a hollow part by uniting a fill with it leaves air against the inner surface, which a slicer prints as tunnels.
- `show.sections` needs shapely and whichever triangulator trimesh finds, not mapbox-earcut by name.
- The skill has a section of trimesh calls that cost a build each to learn: the cut and section functions, batching `contains` and ray queries, `split` on an open mesh, booleans in 32 bits, icospheres sharing directions, revolve profiles, and `centroid`.
- `show.sections(mesh)` cuts the part in half three ways, across its own principal directions, and shows each half coloured by its wall thickness with the cut face in blue, for looking at a part before changing it. `3d-base sections part.stl -o cuts.png` writes the same. Needs shapely and mapbox-earcut, installed with `3d-base[sections]`.
- `mesh.sound(mesh)` is one call for whether a part is sound to print, with every reason it is not in plain words: not closed, more than one piece, a sealed void, a file that reads back with a hole or a loose piece, a wall too thin over a real distance. `3d-base sound part.stl` does the same and exits 1 on any fault.
- `show.caption(text, width)` draws a caption into an image to stack with pictures. It wraps words into lines at one type size rather than shrinking the type, and only a word wider than the band shrinks it. Needs Pillow, installed with `3d-base[captions]`.
- `as_written` counts as loose only the pieces outside the largest one. A closed shell inside the part overlaps it, and a slicer prints overlapping shells as one solid.
- `as_written` reports `loose_mm3`, the volume of every piece but the largest, and is `ok` when there is no hole and nothing loose beyond it (0.5 mm3 by default). A boolean's slivers at a touching edge pass, a real second piece does not.
- `print_thin_spots` reads a place's `typical_width_mm` from the points short of the bar it names. A group split evenly between an upright wall and a nearly flat plate averaged the two and reported a width of thousands of millimetres.
- `base3d.mesh.as_written(mesh)` writes the mesh as an STL, reads it back as a slicer would, and counts bodies, holes (edges with an odd number of faces) and touches (edges shared by four faces). A boolean can leave vertices apart only by their index, and a 32-bit file welds them.
- The skill has a section on walls that print, the read-back check, and booleans that leave touching surfaces.
- `print_thin_spots(..., backed_mm=1.0)` leaves out ridges, teeth and grooves on a thick wall. A point whose ray meets the part again within `backed_mm` after leaving it is detail, which the slicer draws as a bump in the outer line, and a free wall has open space behind it.
- `print_thin_spots(mesh)` judges each wall as the part lies on the plate. A wall standing upright needs two lines across a layer (`line_mm`, 0.8) and a plate lying flat needs two layers through it (`layer_mm`, 0.4), and a sloping wall is judged both ways. Each place says which it is short of. `3d-base thickness part.stl --printed` does the same from the command line, with the part's +z up.
- `thin_spots` gives each place its median reading as `typical_mm`, beside the thinnest one. Material is really thin right next to a sharp edge, so a small place with a low `mm` is an edge. A wall too thin to print is large and thin throughout.
- `base3d.thickness`: how thick a part is at each point of its surface (a ray straight in from each sample point to the far side), `thin_spots(mesh, bar_mm)` for the places thinner than a printer can draw, grouped and thinnest first, and `face_thickness` to colour a picture by it. A surface written twice is passed through rather than read as a wall, and a closed mesh written inside out is read from the right side. `3d-base thickness part.stl --bar 0.8` prints the same as JSON and exits 1 when anything is under the bar. `rtree` is now a dependency, for trimesh's ray queries.

## 0.2.0

- A Claude Code skill for judging models from pictures, installed with `3d-base skill`

## 0.1.0

First release.

- `render`, a headless depth-buffer renderer with a headlight and crease-aware smooth shading
- `frame_on`, `tile`, `sheet` and `save_png` (PNG with the standard library only)
- `display_mesh`, the mesh with the same normals stored for web viewers
- `load_clean`, `voids`, `report` and `surface_points` for exported STL files
- The `3d-base` command with `render` and `check`
