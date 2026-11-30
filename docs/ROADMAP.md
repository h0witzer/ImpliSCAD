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
  `spring` (built), a helical sweep (its engine built, to be reached through BOSL2's own
  modules), `thread`, `fillet`, `smooth_union`, `shell`, `offset3d`, `lattice`.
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

**Licensing.** ImpliSCAD is AGPL-3.0-only and offers no commercial license (Derek,
2026-11-28: the commercial offering is ImplicitCAM's, a separate scope). OpenSCAD is
GPL-2.0-or-later: its code may be taken under GPL-3.0, whose section 13 lets it be combined
with AGPL-3.0 code. So OpenSCAD code may be ported here.

**So: OpenSCAD is a specification, a test oracle, and a source where porting is the better
route** (the language's exact rules, `$fn`/`$fa`/`$fs` fragments, `sphere`'s rings,
`polygon` fill rules, built-in functions).
- Ported or translated code keeps OpenSCAD's copyright notice and its GPL-2.0-or-later grant
  in the file it lands in, and the commit says where it came from.
- Behaviour is still checked by observation: run OpenSCAD and compare trees, values and
  pictures.
- The test corpus (`tests/data/scad`, 349 files) is used from the clone in place.
- **Ported code stays in `isc-scad`** (the language front end). The renderer side
  (`isc-view`, `isc-tape`, and whatever else is meant to go back into ImplicitCAM, which is
  also offered under a commercial license) contains none of it and does not depend on
  `isc-scad` (Derek, 2026-11-28).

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

### M1: the viewer (first cut, 2026-11-27)

`crates/isc-view`, ported from ImplicitCAM's icam-sim at 5aa4c06: the part cache's layout,
box decisions, 16-bit packing, air skips and placement (`cache.rs`), and the caster's part
view (`caster.wgsl`: the brick walk, the exact in-cell cubic hit, the smooth lit normal, the
level stitching). Brick reading is ImpliSCAD's: a `FieldSource` trait, implemented by the
model's generated kernel with double-precision re-reads near the surface. No node is stored
as zero: the zero rule's side is stored a step off, so the caster draws no cracks or skins.
The window bakes coarse to fine in the background as the view moves and reloads the model
when its file changes. `view --shot --check` compares every pixel's ray with the exact
field (README table).

Still to do for M1:
- **Screen-space detail, measured and set aside** (2026-11-27). Levels about the orbit
  target with cells a pixel wide there, each twice the last, already are screen-space
  detail for an orbiting view (as clipmaps about a game's player are): a 64-brick level
  spans about the screen at its own resolution. Two alternatives were built and measured
  against that on the bracket and the 1,000-hole plate. Placing each level along the line
  of sight where its cells are a pixel wide (at twice the size, to reach the screen's
  edges) with the caster choosing a level per ray by its footprint baked 4 to 5 times the
  bricks (234,810 against 59,368 on the plate zoomed 6x) and drew no faster. Leaving out
  the bricks the view cannot see saved 0 to 17 % of bricks but made orbiting bake again past
  a few degrees of turn, where orbiting baked nothing before. Neither was kept. Bake time is
  the kernel reading every operand at every node (M2).
- **Frame time, measured** (`view --shot --bench`, stages switched off with
  ISC_CASTER_FLAGS): 7.5 to 17 ms a frame at 900 x 600 to 1200 x 800 on an AMD integrated
  GPU, 30 ms on the 1,000-hole plate zoomed 6x. There, the in-cell solve is about 40 % of the
  frame and smooth lighting nearly nothing; each level alone draws in 10 to 12 ms but four
  together in 30, so the stitching between levels is worth a look. The window's stutter is
  not frame time: it is the window's thread replacing buffers and copying tens of megabytes
  when levels arrive. With the baker moved to keep levels (2026-11-27) the plate drives
  smoothly but sharpens slowly: the bake, M2.
- **Kept box decisions and scrolling**: now part of M2 (incremental bakes).
- **Local frames on the GPU**: the kernel reads in model coordinates; fine levels far from
  the origin want a frame per brick, as ImplicitCAM's kernels use.
- **The thin-feature floor**: icam-sim refines features thinner than a cell; for CAD input it
  needs a floor tied to the view (near-coincident faces leave 1e-13 mm slivers).
- **Picking and a panel**: the point under the mouse (the caster's `fs_hit` is there), and
  the model's notes and errors in the window.
- **Moving back**: once proven here, ImplicitCAM's part cache becomes one `FieldSource`.

### M2: the bake (design, 2026-11-27)

The viewer draws smoothly but sharpens slowly. The 1,000-hole plate zoomed 6x bakes
59,368 bricks (51M nodes) in 5.4 s: 3.6 s of it in the GPU kernel call (about two thirds
evaluating every hole at every node, the rest moving points up and values back), 0.9 s
re-reading near-zero values in double precision, 0.8 s making the point list on the CPU,
0.3 s packing. Box decisions take 0.01 s. Zoomed 20x: 103M nodes in 9.5 s.

M2 rebuilds the bake from the best measured implementations, each credited below. The
goal is sharpening within a few frames and no frame waiting on a bake.

**What is taken, and from where.**

| Source | Taken | Not taken |
|---|---|---|
| Mike Turitzin's SDF game engine (YouTube, il-TXbn5iMA) | A scene as data (edits: a shape, a transform, an operation); a box tree over the edits shared by CPU and GPU, used both to find the edits a brick needs and to find the bricks an edit invalidates; all evaluation for drawing on the GPU, written straight into the atlas; clipmaps (already here); regenerating only changed bricks each frame; a depth buffer out, so meshes can be drawn with it | Smooth blends (not OpenSCAD), and the culling he calls "not technically mathematically correct": ours is exact (below). One-byte values: kept at 16 bits while the caster solves the exact in-cell hit |
| Aaron Pribadi's Prospero renderer (2025; fastest CPU entry, 0.29 ms at 1024 x 1024 on an M1 Air) | Whole shapes as single instructions (his `OP_LINE`, `OP_ELLIPSE`, recognized offline from arithmetic); the implicit test pushed down through min and max (`min(x, y) <= t` becomes `x <= t \| y <= t`); one forward pass bounding every instruction over all children of a region at once (his 4 x 4 tiles in 16 SIMD lanes), recording per child whether each instruction is settled and a `link` that skips a settled and/or; a backward pass per child that walks only live instructions, so its cost follows the short tape | Offline, untimed preprocessing: ours runs at every reload and is timed. Signs only: we need values within the clamp, not just signs (below) |
| Keeter's MPR (2020) and Fidget (2025) | A generic interpreter over tapes instead of compiled per-model code; simplify as regions subdivide, so the deep tapes are tiny ("200x smaller" at the pixels); interval bounds | Interval arithmetic: our fields are 1-Lipschitz, so a value at a box's center plus or minus its half diagonal bounds every instruction at once (Keeter's "gradients are the new intervals", which our box decisions already use) |
| Janos Meny's renderer (2 ms) | Leaves evaluated as a batch over a fixed tile; interval work batched for instruction-level parallelism | |
| CF Bolz-Tereick's entry | "Demanded information": compute each value only as precisely as the answer needs | |
| Kevin Wang's CUDA entry; our WGSL generator | | Per-model compiled code. Fastest raw (0.5 ms at 4096 x 4096 on an RTX 4090) but about 2 s to compile, which Keeter calls less suitable for interactive work. Our generator turned the plate's union into a 1,000-case switch on 2026-11-27 and the bake stalled past 10 minutes (cause not confirmed; the half-built code is set aside) |

**The demanded window, and why pruning changes no stored value.** The cache stores each
node's value clamped to [-c, c] (c a cell's diagonal). That is all the information it
demands, so the tape for a region may change any value that lies beyond the window, as long
as it stays beyond it on the same side. min, max and negation are monotone and a transform
divides by a positive norm, so a subtree whose bound lies wholly at or above c over a region
can be replaced by a constant above c (and below -c likewise), a min whose one side is
wholly below the other keeps that side, and a union term `max(operand, distance to its
box)` whose box lies farther than c from the region drops out. Each rule leaves every value
inside the window exactly as it was. This is Pribadi's push-down of `<= 0` with a window
for the threshold, and Bolz-Tereick's demanded information with the clamp as the demand.
Nodes the GPU reads within single precision of zero are still read again in double
precision on the full model, exact zeros by the zero rule (M0).

**Steps, each with its measurement.**

1. **The tape** (a new crate). The field tree flattened into instructions: primitives
   (sphere, cuboid, frustum, extrude and revolve of a 2D shape, polyhedron, box) each with
   its transform folded in (min, max and negation commute with a positive scale, so every
   transform moves down to the leaves as one affine map and one divisor), and min, max and
   neg over them. Parameters are data; 2D shapes and meshes are tables the instruction
   points into. A CPU interpreter in f64 and f32. Measure: values equal to `Solid::sd`
   on the test models and the fixtures; the time to build the plate's tape.
   *Done 2026-11-27* (`crates/isc-tape`, `impliscad tape`). Equal to the tree to the bit
   on 20,000 points of the bracket and of the plate, and within 1e-12 of the model's size
   on every node kind (tests). The plate: 4,002 instructions (2,001 shapes: the plate,
   1,000 holes and their 1,000 box terms), built in 0.27 ms. Read whole, the tape costs
   40 us a point against the tree's 0.05 us, which skips far holes through its box tree:
   the gap step 2 closes. The single-precision interpreter comes with step 3, as the GPU
   interpreter's reference.
2. **Specialize while subdividing.** The coarse-to-fine box split the cache already does,
   carrying a tape per box. Each split runs one forward pass over the parent's tape for all
   eight children (or 64, as Pribadi's 16) and one sparse backward pass per child, by the
   window rules. A root settled beyond the window is an air or solid box, so the box
   decisions become this pass. On the CPU with rayon first: there are thousands of boxes,
   not millions, and the tapes shrink fast; it moves to the GPU, MPR style, if the
   measurement says it dominates. Measure: tape length per level on the plate and bracket;
   every brick's tape gives the full tape's clamped value at every node (test).
   *Done 2026-11-27* (`isc_tape::Tape::specialize`; the cache's descent carries a tape per
   box, and reads each brick from its own, on the CPU until step 3). Inside every region of
   the tests the specialized tape gives the full tape's clamped value to the bit, and
   settled regions are wholly on their side. The plate's 4,002 instructions come down to
   7.2 a brick zoomed 6x (5.1 zoomed 20x, at most 38); the bracket's 42 to 5.3 (3.6 zoomed
   8x). The same bricks are decided whole as before, and `view --check` gives the same
   figures on the plate zoomed 6x and the bracket at 1x and 8x as the path before. Bakes
   (1200 x 800, the path before in brackets, the GPU kernel reading every node): the plate
   0.33 s (0.90), zoomed 6x 0.87 s (5.43), zoomed 20x 1.37 s (9.46); the bracket 0.47 s
   (0.79), zoomed 8x 1.59 s (2.91). That is on the CPU, in double precision, with no GPU;
   step 3 moves the brick reading to the GPU.
3. **Bricks on the GPU, written in place.** One fixed WGSL interpreter (no per-model
   compile): a workgroup per brick, its threads over the nodes, all reading the brick's
   tape in step. It runs on the renderer's device and writes straight into the atlas; slots
   come from a free list. Only the near-zero nodes come back, as a short list, and their
   double-precision values go up again. Measure: the plate zoomed 6x and 20x against 5.4 s
   and 9.5 s; `view --check` still 0 rays through material and 0 stopping on nothing.
   *3a done 2026-11-28* (`isc-view/src/bake.rs`, `bake.wgsl`): the interpreter, on a GPU
   device of its own, sending packed bricks back to the CPU cache. Writing in place (3b)
   needs the bricks kept on the GPU, which is step 4's store, so it comes with step 4.
   Bakes at 1200 x 800, GPU against the same tapes on the CPU against the kernel before
   M2, run interleaved: the plate 0.08 / 0.24 / 0.57 s, zoomed 6x 0.25 / 0.58 / 2.38 s,
   zoomed 20x 0.46 / 0.98 / 4.55 s; the bracket 0.15 / 0.26 / 0.78 s, zoomed 8x 0.65 /
   0.92 / 2.85 s. The GPU's own share is small (about 80 ms for the plate zoomed 6x, 51M
   nodes, read back included); the rest is the CPU's store and the levels' assembly,
   which 3b and step 4 remove. `view --check` gives the figures it gave before M2. A test
   compares the GPU's bricks with the CPU's node by node: the same sign everywhere, values
   within single precision.
   Two findings on the way. Faces on grid layers (by design since M0) put whole layers of
   nodes at exact zeros, 1.5M of the plate's and 2.9M of the bracket's zoomed nodes, each
   read again on the CPU through the full zero rule: 0.25 s and 1.1 s. Where one shape
   alone reads zero there, a primitive of nonzero size, the zero rule's answer is inside
   (`Tape::lone_zero`, with its proof; union box terms are transparent there because a
   box holds its operand); tested against the full rule on the fixtures. And that test
   found a bug in the full rule from M0: `Union::touching` skipped box-tree nodes whose
   box distance rounded to 3.6e-15 at a point on their face, so on the bracket's cross
   hole, tangent to such a face, the rule found no operand and read surface as air. It now
   tests boxes by exact comparisons (`Aabb::holds`), with a regression test.
4. **Incremental, on a budget.** Bricks are kept on the GPU by level and grid position. A
   level that moves bakes only the bricks it gains (scrolling). A reloaded model is compared
   with the last by its instructions; the boxes of the changed ones, grown by the clamp,
   are the bricks to bake again (the engine's edit invalidation). Each frame spends at most
   a fixed slice of GPU time baking, nearest the target and coarse before fine, and draws
   with what is there. Measure: the longest frame while sharpening (target: none over
   33 ms) and the time from a zoom to full detail.
   *Done 2026-11-28, with 3b* (`isc-view/src/store.rs`; the window's store baker). The
   atlas lives on the renderer's device and the bake kernel writes each brick into its slot;
   a word of flags a brick and the nodes left to double precision come back, their values
   going in again through a small patch kernel. Bricks are kept by level and grid position:
   a level placed anew bakes only the bricks it lacks. Bricks waiting are ABSENT in their
   map and the caster reads the next coarser level across the coarser brick there, so a
   sharpening view never shows a hole. Steps of 2,048 bricks, coarse levels first and
   nearest the view's center first; maps published every 33 ms and when a view is whole;
   air skips worked out once a placement (ABSENT counting as not air, which stays right as
   bricks come) and again when a level is whole. A slot evicted is reused only after the
   window has applied a publish that no longer draws it. A reload compares the tapes
   (`Tape::changes`): with the same instructions, only bricks within a clamp of the changed
   shapes' old and new boxes are dropped; a change with no box of its own (a slab or a 2D
   shape), other instructions, or a moved model box drops everything.
   Measured (`view --drive 5`: five zooms by half toward the model under the middle of a
   1200 x 800 view, headless, steps and frames in turn): the plate reaches full detail in
   0.16, 0.29, 0.48, 0.67, 0.80 and 0.64 s per zoom, finding 0, 11,907, 23,814, 29,362,
   57,289 and 62,799 bricks already baked; the bracket in 0.34 to 0.65 s. A step takes 3 to
   5 ms on the GPU (12 to 14 ms the first, with the pipeline's warm up). Frames drawn while
   a view sharpens took 6 to 37 ms on the plate and 10 to 44 ms on the bracket: under the
   33 ms target until the deepest zooms, where it is the frame itself, five to seven levels
   stitched (M1's finding), not the bake. The window's baker plans (10 to 56 ms) and does a
   step's CPU work off the window's thread. An edit moving one of the bracket's holes half a
   millimetre drops 876 of 29,938 kept bricks and bakes 888, and every kept brick is, bit
   for bit, what a fresh bake of the edited model holds (test). `view --shot --check` gives
   the figures it gave before.
   Still open: the frame cost of many levels at deep zooms; planning each placement anew
   (descending a whole level) rather than scrolling it.
5. **Detail by distance from the eye** (*done 2026-11-28*, `store::choose`; `ISC_LOD=pivot`
   gives the clipmaps about the orbit's center back, to compare). Detail about the pivot
   put the finest cells where the view turns, not where the surface is near the eye:
   pivoting about the far end of the plate and swinging the eye in left the near surface
   in the coarsest cells, and the finest cells were never where one looked. A level of
   cells of side h is right where a pixel is about h wide, h / alpha from the eye; no
   64-brick level covers that band at a pixel a cell (about 150 bricks across), so the
   levels nest outward from the surface nearest the eye. The model's visible points are
   found by tracing the exact field along a 24 x 16 grid of rays; the finest level is the
   one the nearest wants, placed about it; each coarser one about the nearest visible point
   in its band, as near it as still holds the finer box, so what a level cannot reach falls
   only to the next. A level bakes only bricks in view (the screen widened by a quarter) not
   inside the finer level's box; the coarsest holds every brick. Two tries failed first and
   are recorded: levels skipping their too-near bricks as ABSENT sent rays through a level
   switch a brick and out of their switches (holes), and a sphere of nearness about the eye
   left the near foreground to the coarsest level wherever the finest box did not reach it.
   Measured against the pivot (`view --shot --check`, 1200 x 800): the plate grazing at 6x,
   cells to 0.0078 mm near the eye against 0.0625, p99 0.39 mm against 2.69, 61k bricks
   against 59k; at 12x looking down, 1,247 rays through material against 1,316 and 35k
   bricks against 81k; the bracket at 8x, 5 against 6 and 54k against 74k; the plate with
   the pivot at its far corner and the eye low over the near end, cells to 0.0625 mm
   against 0.25 and the near holes sharp where the pivot's were blurs. Zooming costs more:
   41 to 61k bricks a zoom against 26 to 36k and 0.76 to 1.27 s to full detail against 0.49
   to 0.81 (`view --drive 5`), the price of the whole view sharp rather than its middle.
   *Then, 2026-11-28:* a level is shown whole. Each cell size has two regions in the map
   buffer, the version on screen and the next; a version reaches the window only once all
   its bricks are baked (the coarsest level's first excepted, so the screen is never
   empty), so the view sharpens a level at a time instead of as a patchwork of cell sizes
   (which detail by distance, with more levels, made plain). Bricks the version on screen
   uses are kept from eviction too. Same check and drive figures as before. And splits are
   kept (scrolling): how a level splits, with each brick's tape, depends on the model alone,
   so it is kept in chunks of 8 x 8 x 8 bricks on the level's grid, and a level placed anew
   splits only the chunks it gains; which bricks each level wants is chosen again, every
   level at once, with a quick hash for the grid keys. Planning time a zoom of the plate
   (`view --drive 5`): 14, 12, 21, 28, 39 and 77 ms, against 17, 17, 39, 56, 70 and 148 ms.
   Orbiting in turns of 10 degrees at 6x (`--drive 6 --turn 10 --zoom 6`): plans of 17 to
   24 ms, and 9k to 24k bricks baked a turn (45k to 54k found), full detail in 0.22 to 0.49
   s; the pivot's clipmaps bake nothing on a turn, the price of detail following the eye.
   The map is still built whole for a placement (a parallel copy from the chunks); indexing
   it by wraparound, as clipmaps do, is the next step if that shows.
   *Frame time, 2026-11-28.* Measured stage by stage in one run (`view --shot --bench-flags`,
   each switch in turn, the least of five rounds: this integrated GPU's clocks wander by
   more than most changes save, so runs in separate processes misled twice), and with a
   picture of each ray's work (switch 32: bricks, level pieces, cells). On the plate grazing
   at 6x, the plate at 12x looking down, and the bracket at 8x, against 38.9, 21.7 and 22.7
   ms a frame: (1) the per-ray arrays of each level's entry and exit, indexed in loops, were
   kept in slow memory; working them out again from the level table where needed took 25,
   15 and 10 % off, and the smaller shader more besides (24.4, 14.8 and 15.0 ms). (2) The
   root of the cubic in a cell, twenty halvings, became ten and the line through the
   bracket's ends, the same hits to the check: 22.8, 13.0 and 12.8 ms. (3) Bricks whose
   nodes are all above zero are crossed as air (`POSITIVE` on the map entry; no hit can
   be in them): 3 to 10 %. Tried and dropped: testing the trilinear's least over the box a
   ray's piece of a cell spans before the cubic, which cost more than it saved. The
   grazing view's cost is rays running along the plate's top face cell by cell (its nodes
   on a grid layer, stored a step inside, make every cell along it a candidate); that is
   what any marcher pays looking along a surface.
   *Hits finished on the exact field, 2026-11-28.* Level boxes are nested with hard faces, and
   on either side of one the cell doubles: edges rounded by a different fraction, the light
   read from a different cache, so a level's edge was seen (six at once inside the plate's
   holes near the eye; switch 256 colors pixels by level). Fading would only have blurred
   it. Now the bake keeps each brick's tape for the caster (`store::Pool`: a header a slot,
   chunks of 16, 32 and 64 instructions in proportion to how many tapes are that long), and
   the caster finishes every hit on it (`refine` in caster.wgsl, the interpreter shared
   from field.wgsl): within a cell and a half either way along the ray, inside the region
   the tape is exact in, the first change of sign in six steps (a ray clipping an edge goes
   in and out again within it), values clamped to the window (beyond it only their sign is
   right), the zero by false position (Illinois), kept only where the exact field there
   reads within a thousandth of a cell of zero, and lit by the exact field's gradient.
   Every level then draws the same surface with the same light, the coarsest's holes
   included (switch 1024 shows hits left as the cache had them). Tapes are given registers
   when packed (`bake::pack_tape`), each value's freed after its last use, so the
   interpreters need 16 rather than a register a instruction: with 64 the whole caster ran
   a third slower, refining or not. Measured with `view --check`: p99 along the ray 0.0201
   to 0.0000 mm on the plate at 12x looking down, 0.0007 to 0.0001 on the bracket, 0.39 to
   0.0005 grazing; the farthest a hit lies in air 0.0001 mm or less; rays the cache sends
   past a rim it rounded still pass it (the same counts). Cost a frame against the commit
   before, run alternately (this GPU's clocks wander a few ms between runs): about 2 to 5 ms
   at the deep zooms (15 to 25 %), 3 ms on the whole plate. On the way: first tapes were
   kept only to 32 instructions, so the coarsest level's hole walls (tapes of 33 to 64)
   were never refined, and that level is what shows while a view sharpens; and eight steps
   of false position on unclamped values left a few hits up to four cells in air, which the
   check caught.
   Rims stayed wrong after that: a ray the cache sends past an edge it rounded never asked
   the exact field there, and patching the misses afterwards (asking the first and last
   cells the ray passed near, sphere tracing them) still left hundreds of rays through
   material and specks at near rims and hole bottoms.
   *Cache or exact field, cell by cell, 2026-11-28* (replacing the finishing above). The
   bake now also measures, at each cell's center where either surface may cross (stored
   corners of both signs, or the exact field within half the diagonal; a cell wholly to one
   side has corners cut at the clamp and would read as wrong where nothing is drawn), how
   far the trilinear value of the stored corners is from the exact field. It keeps a class a
   cell, two bits (at most a 32nd of a cell, an 8th, a half, more), twice: as read, and
   widened to the largest among the cell's neighbors (a rim's error is largest at the edge,
   which may pass near a corner and far from the center). Both follow the values in the slot
   (cache.rs `WORDS`, 365 words to 429), and the brick's worst goes in bits 24 to 29 of its
   map entry. The caster marches a brick with any error with the exact field at hand
   (`march`): a cell is traced on its tape (`trace_exact`: sphere traced, each step at least
   half a pixel, the crossing by false position, the normal the exact gradient) where its own
   class allows more than half a pixel at its distance (`ERR_PX`: the cache's hit would be
   visibly off); and where the cache finds no hit but the ray itself (the least of the cubic
   along it, not the cell's least corner) comes within the widened bound of zero and its
   path through the cell is longer than half a pixel (it may clip surface the cache rounded
   away; whatever it misses lies in the cell). Cells whose corners all read more than the
   bound cannot hold the exact surface and are skipped, bricks the cache reads as all above
   zero included. Everything else is the cache's. `refine`, `finish` and the near-miss
   records are gone; switch 512 keeps to the cache, 1024 tints exact hits, 2048 colors hits
   by their brick's error, 4096 traces every cell. The check now counts a ray as through
   material only where the stretch it misses is longer than half a pixel there (thinner
   cannot be seen, and the caster may step over it).
   Measured, `view --check` (rays through material, p99 along the ray), cache alone against
   this: plate at 6x grazing 0 / 0.39 mm to 0 / 0.001; at 12x looking down 878 / 0.020 to
   3 / 0.003; at 25x into the holes 605 / 0.001 to 2 / 0.0006; whole plate 0 / 3.2 to 0 /
   0.10; bracket 22 / 0.0007 to 0 / 0.0007; bracket at 8x 5 / 0.0002 to 0 / 0.0002. Frames,
   the same run, cache alone to this: 43.3 to 165.7 ms grazing, 23.3 to 42.1 and 27.7 to
   40.8 deep, 4.5 to 34.6 on the whole plate, 5.7 to 9.9 bracket, 23.0 to 37.6 bracket at 8x
   (this GPU was in a slow spell: the cache alone ran 2.8 ms on the whole plate earlier).
   The bake: 0.23 to 0.31 s on the plate at 12x. On the way: one error for the whole brick
   traced its flat cells as well as its rims (as costly as tracing everything); a class from
   the center alone, unwidened, let 61 rays through; the cell's least corner as the test
   traced every cell a grazing ray passed over; a quarter-pixel allowance cost ten times
   the cache on the whole plate, and half a pixel without the miss test left specks.
   *Taken out of the caster the same day.* Tried in the window, rims showed a ragged fringe
   (cells traced sharp beside cells drawn from the cache with its bevel) and the frame rate
   collapsed while a view moved or sharpened: on the coarsest level alone (switch 8) a frame
   was 6 to 7 ms on the cache and 156 to 212 ms with this, its cells being several pixels
   wide so nearly every rim cell was traced. The timings above were all of sharpened views
   and hid it. The caster draws from the cache alone again (cache-only after the removal:
   coarsest level 4 to 9 ms, sharpened 5 to 28 ms on the six views). The bake still measures
   the error and keeps both classes and the brick's worst (switch 2048 shows it), for the
   next step: a brick whose error is more than half a pixel at its distance asks for the
   next finer level, so rims come out sharp from one consistent cache and the cost is in
   the bake, not in every frame.
6. **Later, measured first:** a 3D texture atlas so the march samples in hardware with the
   exact in-cell solve only in the last cell; a depth buffer out.

### v1: OpenSCAD's remaining operations, and the viewer

- **The conformance harness.** Run OpenSCAD over its own test corpus to `.csg`. Read every
  file. Compare volumes and sampled inside/outside against OpenSCAD's own mesh output at
  high `$fn`. Report each module that is unsupported or disagrees. This needs an OpenSCAD
  binary on the test machine (none is installed yet).
- **`hull()`** of convex children by support functions, the same method as ImplicitCAM's
  tool solids. Hulls of non-convex children hull their convex hulls. *Done on the CPU,
  2026-11-29* (`Solid::Hull`, `Shape2::Hull`, hull.rs): the hull is the intersection of its
  supporting half-spaces, so its field is sd(p) = max over unit n of n . p - h(n), exact
  inside and outside, with h the largest of the children's supports. Children are read only
  as convex pieces with exact support points (primitives, mesh and polygon vertices, plane
  shapes laid flat or revolved through a wedge, outlines by their curves' extremes, scaled
  extrusions by their two ends, nested hulls); an intersection, a difference, a twist or a
  helix inside a hull is refused. The max is a certified branch and bound over patches of
  directions (the circle's arcs for a 2D hull): a patch's ceiling is the exact maximum over
  it of the min of the half-space fields of the support points found at its center and
  corners, solved in the cube face's own coordinates, with rounding allowances where the min
  changes operand. Closed forms (spheres at a box's corners, a capsule, a rounded plate, a
  cube from its corners, a rounded rectangle) agree to 5e-12 of the hull's size, always on
  the safe side; about 0.5 ms a point on one CPU thread. Nothing of the hull's surface is
  built: a per-query expanding polytope (EPA) was tried first and removed, as tessellation.
  A WGSL port of the search (hull.wgsl) validates but spills on an integrated GPU (2.4 ms a
  point, long enough per batch to reset the display driver) and single precision cannot
  close its bracket everywhere, so the GPU never runs it. *The viewer draws hulls,
  2026-11-29:* a brick whose tape reads a hull is baked on the CPU (`bake::on_gpu`) and the
  caster draws it from the cache alone. The bake reads a hull only as far as the value it
  stores needs (`Tape::eval_ops_within`): to a quarter of a 16-bit step, and only until the
  node is proven beyond the clamp band; min, max, negation and extrusion are monotone and
  1-Lipschitz, so the stored value is the one an exact read gives. tests/fixtures/hull.scad
  at 1200 x 700 baked in 48 s (4,995 hull bricks), against more than 5 minutes before the
  early stop. *Then 7.5 s:* the bake reads to h / 256 (a cell is drawn by trilinear
  interpolation, whose own error on a curve is near h / 32), and each thread carries its tree
  of patches from node to node (`Convex::sd_within`): a ceiling proven at a holds at p raised
  by the most n . (p - a) over its patch, so whole regions of directions stay set aside and a
  node on a curve needs 2 to 4 fresh bounds; the specializer reads hulls the same way, with
  the error carried through its intervals. 3.6 million reads at 1 to 2 us of wall time each
  (16 threads on 8 cores, memory-bound): seconds, not a fraction of one. *The search on the
  GPU, 2026-11-29, measured and set aside:* rewritten to keep the common bound in registers
  (hull.wgsl, run only in small timed batches), 64 points took about 390 ms; a build counting
  its work showed about 25 tie solves per hull per point, since the cheap bound cannot close
  where the field peaks on a kink, which is most of a hull's surface. *Then aspects:* over a
  brick the hull's field is usually a simpler one, proven on the CPU per brick by the same
  search with p ranging over the brick's ball (`Convex::holds_parts`, `Convex::holds_half`):
  one piece's own field, two spheres' round cone (`Kind::RoundCone`), or one supporting
  half-space (`Op::Half`, single precision as the GPU reads it, its rounding taken from the
  tolerance). The brick's tape reads that instead and the brick is baked on the GPU
  (`Tape::hull_aspects`, called by the cache's descent). Proven fields agree with the full
  search to 1e-11 in the tests. The fixture at 1200 x 700 (one level, h = 0.25 mm, so a
  brick's ball is 1.7 mm across against 2 to 4 mm radii) moves 1,647 of 4,995 hull bricks to
  the GPU: 5.3 to 5.5 s against 7.6 to 8.9 s, interleaved. The rest are where a brick spans a
  face and a curve (no single aspect holds; a half-space is a lower bound and a piece an
  upper one, so the two cannot be combined by min or max), 2D hulls (no aspects yet), and
  corners. Found on the way: the carried reader had no split budget and descended fresh
  patches in arbitrary order, so an exact read peaking on a kink could split without end;
  it now bounds fresh children before descending and stops at `BUDGET`, as `bracket` does.
  Next: aspects for 2D hulls (a circle, a half-plane), and bricks split into parts proven
  apart.
- **`minkowski()`** with a convex operand, as a sweep. A sphere operand needs the exact
  distance of a boolean result, which is the open problem below. *Convex operands done,
  2026-11-29* (hull/minkowski.rs): a sum of convex sets is convex and its support is the sum
  of theirs, so it is read exactly as a hull is, from one piece whose support is that sum
  (`PartKind::Sum`), with everything hulls have: the exact search, the carried reader, the
  viewer's CPU bricks and the half-space aspect on its faces. A sum distributes over
  unions, so operands made of convex pieces under affine maps (spheres, boxes, cylinders,
  convex polyhedra and polygons, circles, squares, hulls, straight or scaled extrusions of
  those) give one convex sum per choice of a piece from each operand, their union the
  node. Anything else is refused by name (a difference, an intersection, a revolve, an
  outline, whose convexity is not checked), since reading it as its hull would be another
  shape. A box plus a ball agrees with the box grown by the radius to 5e-12, inside too.
  tests/fixtures/minkowski.scad first baked in 104 s: its faces lie on the grid, a tenth of
  the nodes read exactly zero, and the full zero rule's normal search, on a sharp edge where
  the field peaks along an arc of directions, ran to its budget (170 to 270 ms a node). A
  hull or sum with an interior is convex, so material lies beside every point of its
  surface and the tape's shortcut decides those nodes (`Convex::interior`,
  `Tape::lone_zero`): 2.0 s, and the hull fixture 2.05 s (it had the same cost). The sign
  near a hull's surface, which a read stopped at h / 256 used to leave to the zero rule
  anywhere within that of the surface, is now proven to 1e-7 of the hull's size
  (`hull::SIGN`), save at a point exactly on a face's plane within h / 256 past its edge;
  and a brick's aspects never move it: where one reads within the tolerance of zero the
  hull itself is read (`Tape::eval_ops_within`), and the GPU sends those nodes back to the
  CPU (`bake::reads_aspects`). Next: the aspect a sum with a ball most needs, the other operand's own field less the
  radius (exact for a convex set), so that a rounded box is read on the GPU.
- **`offset()`** in 2D: exact for single primitives and polygons (the polygon's offset is
  the field's level set, with `delta` and `chamfer` as rules), and the same open problem for
  boolean results.
- **Twisted and tapered `linear_extrude`**, each with its own Lipschitz bound. *Done,
  2026-11-28* (`Solid::Twist`, sweep.rs): the continuous twisted and scaled sweep, never
  OpenSCAD's `slices` stack, as a proven bound with exact sign and surface (derivation in
  sweep.rs; GPU within 5e-6 of the CPU). OpenSCAD's semantics are matched (twist turns
  clockwise, scale after twist, `center`, `v`, which the old lowering ignored). A top scale
  with one zero component is refused. example020's spring shows what continuity reveals:
  its round wire exists only because `$fn` makes each slice turn exactly one of its 16
  straight-chorded segments, so the continuous twist of what the file draws is grooved. A
  native helix sweep would give the round wire neither OpenSCAD nor the file can express.
- **Partial `rotate_extrude`**, intersected with an exact wedge. *Done, 2026-11-28*
  (`Solid::Sector`): exact, not intersected, the end caps included, for sweeps past 180°
  and negative angles; OpenSCAD's angle and `start` conventions matched.
- **`text()`**, glyph outlines as exact 2D fields of their quadratic and cubic pieces.
  *Done, 2026-11-28:* `Shape2::Outline` (outline.rs) carries segments, quadratic and cubic
  Beziers, circular and elliptical arcs under the nonzero or even-odd rule, exact on the CPU
  (nearest points by monotone root isolation; 1.5e-14 against brute force) and on the GPU
  (2.7e-5 against the CPU, no sign errors), through every layer. text.rs lays a string out
  by OpenSCAD's rules (fonts found as OpenSCAD finds them, shaped by rustybuzz, its size,
  alignment and direction) but with the font's own curves, unrounded: OpenSCAD's FreeType
  grid and pixel snapping are not reproduced (Derek, 2026-11-28). In 66 of 66 oracle cases
  every OpenSCAD vertex lies within 9.75e-5 of the size of the exact curves, 4.7e-4 where
  OpenSCAD's alignment snaps to a pixel.
  Not matched: fonts whose own hinting moves points (Tahoma), and OpenSCAD substituting
  another font for an unknown one (an error here). Two thresholds want Derek's review under
  decision 5: an arc end within about 2e-13 of the next piece's start is joined to it, and an
  angle within 4 ulps of a quarter turn is read as one.
- **`import()`** *(DXF, STL, OFF and OBJ done, 2026-11-28: the DXF reader is crates/isc-dxf,
  arcs and ellipses exact, even-odd fill; 52 DXF cases and 36 of 44 mesh files match the
  oracle, the other 8 failing in both; `dxf_dim()` and `dxf_cross()` match 60 of 60. DXF
  points are snapped to OpenSCAD's 1/1024 grid, which also decides which ends join into
  loops: kept deliberately, so loops match OpenSCAD's on any file, however sloppy the
  writer (Derek, 2026-11-28))*: STL, OBJ and 3MF as polyhedra with a box tree over their triangles, and
  STEP through ImplicitCAM's exact evaluator (`solid3::Exact`). No other implicit tool can
  import STEP exactly.
- **The viewer**: M1's remaining items and M2.
- **3MF export** next to STL.

### v2: the language

The Rust evaluator and the field-native modules (above).

*Evaluator, 2026-11-28* (`crates/isc-scad`, ported from OpenSCAD's src/core with its notice
in each file). A `.scad` file is now evaluated in-process into the same tree of calls
OpenSCAD's `.csg` export holds, so lowering is shared and OpenSCAD is the oracle;
`ISC_EVAL=openscad` keeps the old route.
- Lexer and parser from lexer.l and parser.y; `include` spliced at lex time, `use` per
  file. All 541 corpus files parse but the four written not to.
- Values, operators and number printing from Value.cc; contexts, lexical variables,
  dynamic `$` variables (a stack of live contexts), user functions with OpenSCAD's tail
  calls, closures, list comprehensions, user modules, `children()`, the control modules,
  object methods, partial trees on error, all from the matching sources.
- Builtin functions (builtin_functions.cc): 439 oracle cases match, values and warnings,
  seeded `rands` included. Geometry modules (primitives, transforms, booleans, extrudes,
  offset, color, import, surface, text, ...): 311 oracle cases match OpenSCAD's `.csg`.
- The whole corpus (`tests/conformance.rs`, against OpenSCAD 2026.11.27's own export):
  534 of 541 files give the same tree to six significant digits, 4 fail in both. Left:
  `textmetrics()` and `dxf_dim()` (fonts and file reading), and Unicode identifier rules
  (OpenSCAD rejects some identifiers this accepts).
- Next: library interception (a call to a known library module, such as BOSL2's
  threads, replaced by an exact field-native one) and the field-native modules; BOSL2 as
  the next conformance set.

*Helices, 2026-11-28* (`crates/isc-field/src/helix.rs`, ImpliSCAD's own, no OpenSCAD code):
- **`spring(r | d, wire_r | wire_d, pitch, turns | h, start = 0, center = false)`**, the
  first field-native module (`crates/isc-scad/src/extensions.rs`, asked for after
  OpenSCAD's modules; `tests/fixtures/helix.scad`). `Solid::Spring`: the distance to the
  helix segment less the wire, exact (nearest points by root isolation over five copies of
  the turn, a fixed set at any count of turns: 1e-14 against brute force, 50 turns
  included; GPU 4e-6 against the CPU). Exact inside too where the wire is no thicker than
  the helix's reach, which a certified interval search decides (`Spring::exact`).
- **The helical sweep engine**, `Solid::Helix` (`helix::helix_sweep`): a profile in the
  (rho, z) plane, a radius offset, pitch, start and sweep angle, handedness; a pitch of 0 is
  a revolve. A proven bound with exact sign and surface: the profile's copies in p's half
  plane scaled by the screw's shear 1 / L(rho), a clamp for the scale's own gradient, a
  guard for the bore, and Twist's hull combination. Near the surface a thread reads 0.99 of
  the true distance or more; sweeps close to the axis with a loose pitch read less (0.25 at
  worst near an auger flight's inner edge). Profiles reaching the axis are refused. Per
  Derek (2026-11-28) no module reaches it yet: BOSL2's `spiral_sweep` and thread modules are
  to map onto it by interception, so there is one spelling. The viewer reads sweeps of one
  plane shape; the field file cannot hold one.
- `view --check` on the demo reports grazing rays at silhouettes (at most half a cell deep,
  none stopping on nothing), as a rod with revolved torus grooves does; the caster's
  rounding of convex edges, not the fields.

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
