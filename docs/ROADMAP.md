# ImpliSCAD: decisions and roadmap

Started 2026-11-27. This page records the decisions behind ImpliSCAD and the milestones
ahead. A change that contradicts a decision needs the decision changed first.

## Why this can work when ImplicitCAM's pure CSG could not

ImplicitCAM set out to build pure implicit CSG, with no trims and no intersection tests.
Fitted B-spline faces from STEP files blocked it: they have no usable exact implicit
(ImplicitCAM `docs/SPAN_IMPLICIT.md`, sections 3 and 4). OpenSCAD input has no fitted
faces. Every OpenSCAD primitive is analytic or a polygon, so pure implicit CSG is available
here without that compromise.

## Decisions

1. **The field is the model.** A mesh is an export format made on request at the cell size
   asked for, never an internal representation. Nothing is tessellated to compute anything.
2. **Every field is 1-Lipschitz, signed, and never larger than the distance.** Primitives
   are exact distances. Rigid and uniformly scaled transforms keep exactness. Booleans and
   non-uniform transforms give bounds. The sign and the surface are exact everywhere. Each
   node reports which it is (`Solid::exact`), and nothing reads a bound as a distance where
   the answer depends on its size.
3. **One double-precision CPU reference.** `isc_field::Solid::sd` is the definition. The
   GPU kernel, the mesher and the renderer are checked against it, and a speed-up that
   changes a value is a bug. The union box tree is exact to the bit (`union3`).
4. **GPU first, generated per model.** Each model compiles to straight-line WGSL with its
   constants inlined. No expression tape is interpreted.
5. **No thresholds decide structure.** Inside and outside come from the sign, polygons from
   even-odd crossing parity, and meshes from winding numbers. The two numbers that look like
   thresholds are labels or export tuning, not structure: the similarity test only labels a
   field exact or a bound, and the mesher's QEF weight only places vertices.
6. **No holes.** The descent's pruning is sound because the field is 1-Lipschitz, the mesher
   places any cell rounding left out, and every crossed grid edge gives exactly one quad, so
   a mesh is closed by construction (`Mesh::open_edges` is 0 in every test).
7. **Unsupported means an error, not an approximation.** A module v0 cannot read stops with
   its line number and the milestone that adds it.

## The language

The options were to run OpenSCAD's language 1:1, design a new language, or extend
OpenSCAD's language.

**Decision (proposed, for Derek): a superset of OpenSCAD.** Existing `.scad` files and
libraries run unchanged, and new field-native modules sit beside the old ones.

- **A new language** would throw away the reason to use ImpliSCAD: the OpenSCAD files,
  libraries and habits people already have.
- **A 1:1 port cannot reach the goal on its own.** The richest OpenSCAD libraries (BOSL2's
  threads, springs, rounded sweeps and fillets) build their shapes as point lists in the
  language and hand the result to `polyhedron()`. By the time any evaluator sees them, the
  facets are already baked in at the library's `$fn`. Running that code faithfully gives the
  same faceted output. Exact springs and threads need modules that say what they mean:
  `helix_sweep`, `thread`, `fillet`, `smooth_union`, `shell`, `offset3d`, `lattice`.
- **So:** OpenSCAD's semantics where a file uses OpenSCAD's modules, plus field-native
  modules that OpenSCAD does not have. Files that use only OpenSCAD's modules stay valid
  OpenSCAD.

Getting there:

- **v0 (built):** OpenSCAD's own evaluator writes the `.csg` tree and ImpliSCAD reads it.
  This keeps exact OpenSCAD semantics with no language code here. `minkowski()`, `hull()`,
  `offset()`, `projection()`, `import()` and `text()` arrive as named operations with their
  children. Library shapes (BOSL2's springs and threads) arrive as polyhedra.
- **v2:** the language evaluator in Rust, an OpenSCAD-compatible front end extended with the
  field-native modules. It is needed for a single install, a browser build, and the new
  modules. It is checked against OpenSCAD's own `.csg` output over OpenSCAD's test corpus.
  The evaluated trees must match.

## Porting from OpenSCAD

OpenSCAD's source is cloned at `C:\Github\openscad` (shallow, commit e11e0d0, 2026-11-26)
for reference and as a test oracle.

**Licensing.** OpenSCAD is GPL-2.0-or-later. Its code can legally be combined into an
AGPL-3.0 project, but code ported from it is not ours to relicense. It could never be
included in ImpliSCAD's commercial licenses, which is what the CLA exists to protect.

**So: OpenSCAD is a specification and a test oracle, not a source.**
- Behaviour is matched by observation: run OpenSCAD and compare trees, values and pictures.
- Where a precise rule must be copied (how `$fn`, `$fa` and `$fs` give fragments, how
  `sphere` places its rings, `polygon` fill rules, the order `resize` applies), it is
  written down as a rule in our own words, with OpenSCAD's output as the test, and
  implemented fresh.
- No OpenSCAD source is pasted, translated line by line, or kept in this repository.
- The test corpus (`tests/data/scad`, 349 files) is used from the clone in place and is not
  copied in.

Derek decides whether that line is right.

## Milestones

### v0: the evaluated tree (done, 2026-11-27)

The `.csg` reader, the field tree, exact primitives, transforms and booleans, the box tree
over unions, the field file, generated WGSL checked on the GPU, mesh export by sparse dual
contouring, a reference picture, and the CLI.

### v1: OpenSCAD's remaining operations, and the viewer

- **The conformance harness.** Run OpenSCAD over its own test corpus to `.csg`. Read every
  file. Compare volumes and sampled inside/outside against OpenSCAD's own mesh output at
  high `$fn`. Report each module that is unsupported or disagrees. This needs an OpenSCAD
  binary on the test machine (none is installed yet).
- **`hull()`** of convex children by support functions, the same method as ImplicitCAM's
  tool solids. Hulls of non-convex children hull their convex hulls.
- **`minkowski()`** with a convex operand, as a sweep. A sphere operand needs the exact
  distance of a boolean result, which is the open problem below.
- **`offset()`** in 2D: exact for single primitives and polygons (the polygon's offset is
  the field's level set, with `delta` and `chamfer` as rules), and the same open problem for
  boolean results.
- **Twisted and tapered `linear_extrude`**, each with its own Lipschitz bound.
- **Partial `rotate_extrude`**, intersected with an exact wedge.
- **`text()`**, glyph outlines as exact 2D fields of their quadratic and cubic pieces.
- **`import()`**: STL, OBJ and 3MF as polyhedra with a box tree over their triangles, and
  STEP through ImplicitCAM's exact evaluator (`solid3::Exact`). No other implicit tool can
  import STEP exactly.
- **The viewer**, ported from ImplicitCAM's `icam-sim`: the sparse brick cache, clipmaps,
  and exact in-cell ray hits, baked from the generated kernel. It is never meshed.
- **3MF export** next to STL.

### v2: the language

The Rust evaluator and the field-native modules (above).

### Open problems

- **The exact distance of a boolean result.** `min` and `max` give the sign and the surface
  exactly, but only a bound on the distance inside a union or anywhere near a difference.
  Offsets, shells and Minkowski sums with a sphere need the true distance. ImplicitCAM
  measured the direct route (nearest points on the curves where two surfaces meet) and
  rejected it for speed and robustness (`EXACT_FIELD.md`). For quadrics and polygons the
  curves are algebraic and the case is easier; this is the research item.
- **STEP export** of the exact model. Every surface piece is labelled with the primitive it
  lies on, so nothing needs fitting, but the edges are where two primitives meet. That is
  B-rep construction at export time; whether that is acceptable is Derek's call.
- **Mesher speed.** Each crossing is bisected by each of the up to four cells around its
  edge, and normals cost six evaluations. Caching crossings per edge and running the cell
  stage on the GPU kernel are the next steps. Today a 4.9M-triangle mesh takes 41 s.
- **Precision.** The GPU kernel runs single precision in world coordinates: errors of
  1e-5 mm at 200 mm. Local frames per brick, as ImplicitCAM's kernels use, come with the
  viewer.
