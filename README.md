# ImpliSCAD

OpenSCAD models as exact fields.

OpenSCAD turns every circle into a polygon and every boolean into mesh surgery, so models
come out faceted and complex ones grind to a halt. ImpliSCAD reads the same models as
exact signed distance fields instead:

- A `sphere(r = 10)` is the sphere, and a `cylinder` is the cylinder. There is no `$fn`
  to tune.
- Booleans are `min` and `max`. They can't fail and never leave a hole.
- A thousand holes cost about what ten do. Each point reads only the operands near it,
  through a box tree.
- Every model compiles to a straight-line GPU kernel. A double-precision CPU reference
  checks it.

It is built on the field engine of [ImplicitCAM](https://github.com/h0witzer/ImplicitCAM)
and shares its discipline: exact where it says it is exact, certified where it says it is
certified, and no holes.

## Status: v0

ImpliSCAD runs the OpenSCAD language itself: a `.scad` file is evaluated in-process into
the same tree OpenSCAD's `.csg` export holds (535 of the 541 files in OpenSCAD's test corpus
give OpenSCAD's tree exactly). A `.csg` file is read as it is, and `ISC_EVAL=openscad` has
OpenSCAD evaluate a `.scad` file instead. From that tree it can:

| Command | What it does |
|---|---|
| `impliscad view model.csg` | A window on the model drawn from its cached field, never meshed; reloads when the file is saved |
| `impliscad view model.csg --shot out.png --check` | One frame offscreen, and every ray checked against the exact field |
| `impliscad info model.csg` | The tree: nodes, whether the field is exact or a bound, bounds |
| `impliscad mesh model.csg -o model.stl --cell 0.2` | A closed mesh read off the field, at any cell size, with sharp edges kept |
| `impliscad render model.csg -o model.png` | A picture ray-cast from the field. No mesh is made. |
| `impliscad field model.csg -o model.field.csg` | The lowered tree as a field file, which OpenSCAD can also open |
| `impliscad wgsl model.csg` | The model's generated GPU kernel |
| `impliscad gpu-check model.csg` | The GPU kernel checked against the CPU reference |
| `impliscad eval model.csg x y z` | The field at one point |

A `.scad` file is run through `openscad` (or `$OPENSCAD`) first, if it is installed.

**Supported in v0:** `cube`, `sphere`, `cylinder` (including cones and frusta),
`polyhedron`, `circle`, `square`, `polygon` (with holes), `multmatrix`, `resize`,
`union`/`group`/`render`/`color`, `difference`, `intersection`, `linear_extrude`
(no twist or taper) and full `rotate_extrude`. The `%`, `#`, `!` and `*` modifiers are
honoured.

**No epsilon fudges.** Parts placed face to face fuse, cuts flush with a face go all the
way through, and parts that only touch intersect to nothing, without the `+0.01` that
OpenSCAD models add to get there. Where the field reads exactly zero, ImpliSCAD decides
inside or outside from the field around the point (the rule libfive uses), so nothing
about the model is moved.

**`$fn`:** circles are exact. An explicit small `$fn` (3 to 8, set by `--fn-polygon-max`)
is read as an intended polygon, such as a hex nut's `cylinder($fn = 6)`, and is built the
way OpenSCAD builds it.

**Not yet:** `offset`, `projection` and `surface`, and `minkowski` of operands that are
not unions of convex pieces (a difference, a revolve, a shape whose convexity is not
checked). Each one stops with an error naming what is missing and where it is planned
([docs/ROADMAP.md](docs/ROADMAP.md)).

Measured on a laptop (AMD Radeon iGPU, Vulkan) with a 200 x 125 x 5 mm plate less 1,000
holes (`tests/fixtures/holes-1000.csg`):

| | |
|---|---|
| CPU field, one thread | 0.063 us a point |
| GPU kernel vs the CPU reference, 1M points | max error 1.1e-5 mm, 0 sign errors |
| Mesh at 0.2 mm cells | 4.9M triangles, 0 open edges, volume within 0.06 % of exact, 41 s |
| Picture, 1000 x 750 | 0.1 s |

### The viewer

`impliscad view` draws the model the way ImplicitCAM's simulator draws stock: its field
cached in sparse 8 x 8 x 8 bricks, in levels around the view (each twice the cell of the one
before, cells about a pixel wide where you look), ray-cast every frame with exact hits
inside each cell. Nothing is meshed. The cache and caster are ported from ImplicitCAM's
`icam-sim` (`crates/isc-view`).

The mouse and keys are OpenSCAD's defaults: left drag turns (shift: pitch and roll), right
drag pans, middle drag moves the center forward and back, shift with right or middle drag
zooms, the wheel (or a trackpad's two-finger scroll or pinch) zooms toward the cursor, shift
and the wheel change the field of view, and a double click makes the point clicked the
center. Ctrl 4 to 9 give the top, bottom, left, right, front and back views, ctrl 0 the
diagonal, ctrl shift 0 centers on the origin, ctrl shift V shows it all, ctrl ] and [ zoom.
Where OpenSCAD zooms toward the cursor's point on a plane through the center, ImpliSCAD
zooms toward the model's surface under the cursor when there is one, so the center, and
the detail baked about it, follow what you zoom into. Panning keeps the point under the
cursor under it (OpenSCAD pans faster). F fits, R reloads, Escape closes.

`--check` traces every pixel's ray through the exact field as well and compares. Measured
(900 x 600 unless noted):

| Model | Levels and cells | Bake | Frame (GPU) | Deepest a ray passes into material | Farthest a hit lies in air |
|---|---|---|---|---|---|
| bracket | 1 level, 0.125 mm | 0.15 s (21.8M nodes) | 2.4 ms | 0.25 cells | 0.29 cells |
| bracket, zoomed 8x | 4 levels, 0.016 to 0.125 mm | 0.62 s | 7.9 ms | about half a cell | 0.06 cells |
| flush-cut hole | 1 level, 0.031 mm | 0.13 s | 2.1 ms | none | 0.01 cells |
| 1,000-hole plate, 1200 x 800 | 2 levels, 0.25 and 0.5 mm | 0.08 s | 2.8 ms | 0.51 cells | |

Bakes read each brick on the GPU from a tape made for it, straight into the atlas the
caster draws from, a few thousand bricks at a time while frames go on; bricks are kept
across views, levels are chosen by distance from the eye (cells about a pixel wide
wherever the surface is), and a saved edit re-bakes only bricks near what it changed (M2 in
[docs/ROADMAP.md](docs/ROADMAP.md); `view --drive <n>` measures zooming in). `--cpu` reads the same tapes on the CPU (0.26, 0.96,
0.19 and 0.24 s on these four); `--kernel` reads every node through the generated GPU
kernel, the path before M2 (0.79, 2.9, 0.69 and 0.61 s). Frames are `view --shot --bench-flags 0`: the GPU's least time a frame over five rounds of ten frames after one to warm up (this integrated GPU's clocks wander from run to run by more than many changes save; the figures published here before were single averaged runs, so not comparable; before
those, single offscreen shots counting the target's setup and the read back, 5 to 10 times
too high). `--bench-flags 0,8,16` times stage switches in turn in one run (caster.wgsl,
`View.flags`).

The caster draws from the cache alone. The cache rounds a convex edge in by a fraction of
a cell (about 0.3 of one at a right angle), so rims show a soft bevel about a cell wide,
and a ray that just clips a rim can pass it (605 of 960,000 rays on the plate looking down
into its holes at 25x). The bake measures each cell's error against the exact field so that
bricks around edges can be baked finer (docs/ROADMAP.md, M2).

## Building

Stable Rust.

```sh
cargo test --workspace --release
cargo run --release -p isc-cli -- info tests/fixtures/bracket.csg
cargo run --release -p isc-cli -- render tests/fixtures/bracket.csg -o bracket.png
```

## Layout

| Path | Contents |
|---|---|
| `crates/isc-csg` | The reader for OpenSCAD's `.csg` tree, and its writer |
| `crates/isc-scad` | The OpenSCAD language: parser, evaluator, builtin functions and modules, ported from OpenSCAD (GPL-2.0-or-later notices in its files) |
| `crates/isc-dxf` | A DXF reader written fresh (what OpenSCAD's import reads: lines, LWPOLYLINEs, circles, arcs, ellipses, blocks, layers, dimensions), returning exact pieces |
| `crates/isc-field` | The field tree: exact primitives, transforms, booleans, box trees. This is the CPU reference. |
| `crates/isc-tape` | The tree as a tape of whole shapes and min, max and negation (M2) |
| `crates/isc-wgsl` | The tree as straight-line WGSL |
| `crates/isc-gpu` | The kernel on the GPU, checked against the reference |
| `crates/isc-mesh` | Mesh export by sparse dual contouring |
| `crates/isc-render` | The reference picture, ray-cast on the CPU |
| `crates/isc-cli` | The `impliscad` command |
| `tests/fixtures` | Models in OpenSCAD's `.csg` form |
| `docs/ROADMAP.md` | Decisions, milestones and the language plan |

## License

Copyright 2026 Derek Van Allen.

ImpliSCAD is free software under the GNU Affero General Public License, version 3 only
(`AGPL-3.0-only`); see [LICENSE](LICENSE). Contributions are accepted under the
[Contributor License Agreement](CLA.md).

ImpliSCAD is not affiliated with the OpenSCAD project. Code ported from OpenSCAD keeps its
copyright notice and GPL-2.0-or-later grant; see "Porting from OpenSCAD" in the roadmap.
