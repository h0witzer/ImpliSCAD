# Working notes for AI agents

Read [docs/ROADMAP.md](docs/ROADMAP.md) first. The decisions there are binding. The most
important ones:

- **The field is the model.** Never tessellate to compute anything. Meshes come out at the
  end, on request.
- **Every field node is 1-Lipschitz, signed, and never larger than the distance.** Say
  whether a new node is exact or a bound, and make `Solid::exact` report it.
- **The CPU reference (`isc_field::solid`) defines every value.** The WGSL generator
  (`isc_wgsl`) must compute the same function. A new node needs `sd`, `bounds`, `exact`,
  its support (`bounds.rs`, exact or flagged as a bound), its surface cones at exact zeros
  (`inside.rs`), and its WGSL, plus cases in `isc_wgsl`'s validation test and `isc_gpu`'s
  check.
- **Ask `Solid::inside`, never `sd < 0`,** whenever the question is "is this material?".
  At exact zeros the value cannot tell a surface from a face two parts share (ROADMAP
  decision 8).
- **Unsupported is an error, never an approximation.**
- **OpenSCAD is a specification, a test oracle, and a source we may port from.** ImpliSCAD
  is AGPL-3.0-only with no commercial license (that offering is ImplicitCAM's), and
  OpenSCAD's GPL-2.0-or-later code may be combined with it under GPL-3.0. Code ported or
  translated from OpenSCAD keeps its copyright notice and GPL-2.0-or-later grant in the file
  it lands in, and the commit says where it came from. The clone at `C:\Github\openscad`
  is the source; the nightly at `C:\Program Files\OpenSCAD (Nightly)\openscad.com` is the
  oracle.
- **OpenSCAD-derived code stays in `isc-scad`.** The renderer side (`isc-view`, `isc-tape`,
  and anything else meant to go back into ImplicitCAM, which is offered under a commercial
  license too) must contain none of it and must not depend on `isc-scad`. Write that side
  fresh, as it is now.

Building: stable Rust. On this machine no default toolchain is set, so run
`cargo +1.99.1-x86_64-pc-windows-msvc test --workspace --release`. `cargo test` does not
rebuild the `impliscad` binary, so run `cargo build --release -p isc-cli` before timing
anything with it. The editor's own Rust build can hold the build lock and load the CPU:
build into a separate `CARGO_TARGET_DIR`, and time old against new side by side, never
against numbers taken at another time.
