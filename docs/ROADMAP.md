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
   non-uniform transforms give bounds. The sign is exact wherever the value is not zero.
   Each node reports which it is (`Solid::exact`), and nothing reads a bound as a distance
   where the answer depends on its size.
3. **One double-precision CPU reference.** `isc_field::Solid::sd` is the definition. The
   GPU kernel, the mesher and the renderer are checked against it, and a speed-up that
   changes a value is a bug. The union box tree is exact to the bit (`union3`).
4. **GPU first, generated per model.** Each model compiles to straight-line WGSL with its
   constants inlined. No expression tape is interpreted.
5. **No thresholds decide structure.** Inside and outside come from the sign, polygons from
   even-odd crossing parity, and meshes from pseudo-normals (or winding numbers for an open
   mesh). The numbers that look like thresholds are labels or export tuning, not structure:
   the similarity test only labels a field exact or a bound, the mesher's QEF weight only
   places vertices, and `resize`'s seeding cell only chooses where a climb starts.
6. **No holes.** The descent's pruning is sound because the field is 1-Lipschitz, the mesher
   places any cell rounding left out, and every crossed grid edge gives exactly one quad, so
   a mesh is closed by construction (`Mesh::open_edges` is 0 in every test).
7. **Unsupported means an error, not an approximation.** A module v0 cannot read stops with
   its line number and the milestone that adds it.
8. **Booleans are regularized, decided by the field, not by a fudge** (Derek, 2026-11-27).
   Where the value is exactly zero, `Solid::inside` reads the field around the point: each
   node gives the open cones of directions in which it turns negative and positive (surface
   normals for primitives; `min` unites negative cones, `max` intersects them, negation swaps
   them, transforms carry them), and the point is inside when some direction leads into
   material. Parts placed face to face fuse, flush cuts leave no skin, parts that only touch
   intersect to nothing, and the surface belongs to the solid. It is libfive's rule
   (`FeatureEvaluator::isInside`), written fresh for exact distance primitives; it has no
   size, changes no value, and is asked only at exact zeros. Rejected on the way: a numeric
   fudge (ImplicitCAD's smallest-double nudge in `difference`); operand perturbation (union
   operands and cutters grown by an infinitesimal), which decides by operator type rather
   than geometry; a single fixed direction, which leaves a convention at edge contacts.
   Fidget has no such rule, and its README calls its meshing much less battle-tested than
   libfive's. Every user of the sign (mesher, renderer, extents, the viewer's bake) goes
   through `inside`; the GPU kernel returns values, and the viewer will send exact zeros to
   the CPU to be decided, as icam-sim's part kernel does with the nodes it flags.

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

### M0: field fixes (done, 2026-11-27)

- **The zero rule** (decision 8): `zero.rs` and `inside.rs`. Two touching cubes meshed at
  0.5 mm cells had 900 triangles inside the solid (a sheet at the shared face) while the
  volume and open-edge checks both passed; now none. The bracket fixture lost about 8,300
  triangles of hidden sheet where its rib meets the base and wall.
- **`resize()`**, OpenSCAD's rule, scaling about the origin from the child's real extent.
- **Tight extents** (`bounds.rs`): exact from the tree for primitives, transforms and
  unions (closed-form supports); below an intersection or difference, from a thin slab
  under the bound when a face survived, otherwise by climbing from coarse seeds along the
  surface. A climbed face is real material, so it never overshoots; it is a measurement,
  not a proof, and the report says which.
- **Polyhedra** (`mesh3.rs`): a box tree over the triangles, sign from angle-weighted
  pseudo-normals for closed meshes (bit for bit the winding number's answer, tested), the
  winding number kept for open ones. Polyhedra stay input data only: library code that
  builds shapes as point lists is to be replaced by native modules (the language plan), not
  served by better polyhedra.
- **The mesher on faces that land on grid nodes** (an OpenSCAD model's round-number sizes
  make that the usual case). A grid node exactly on the surface is its edge's crossing, and
  a crossing exactly on the surface takes the surface's own normals from the zero rule's
  structure (`Solid::surface_normals`: every face's at an edge or corner) instead of a
  finite difference, which blends faces across an edge. A box meshed on a grid through its
  faces, edges and corners comes out with every vertex within 1e-12 mm of its surface. A
  half-cell grid offset was tried first and removed: it dodged the alignment instead of
  handling it.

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
- **The viewer**, ported from ImplicitCAM's `icam-sim` (its part cache, the caster and the
  clipmap levels, behind a `FieldSource` trait): the sparse brick cache baked from the
  generated kernel, exact in-cell ray hits, never meshed. The bake prunes per brick the way
  Keeter's massively parallel rendering prunes per tile: each brick's kernel gets only the
  operands whose 1-Lipschitz bound says they can matter there (icam-sim's stock cache
  already bakes each brick from its own list of moves); today's kernel evaluates every
  union operand at every point. Exact zeros go back to the CPU's `inside`. The cache's
  thin-feature refinement needs a floor tied to the view, or CAD slivers left by
  near-coincident faces (1e-13 mm) would be chased like CAM onion skins.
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
