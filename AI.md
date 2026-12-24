# AI Contributions — yapocis-rs

*About AI slop.* Fair enough: nearly all of the code in this repository was written by a machine, and so was most of this file. Call it instant ramen. It is fast, it is cheap, it is genuinely edible, and nobody should pretend it simmered on a stove all afternoon. The honest answer is not a claim about quality but the record below: what the maintainer decided, what the model wrote, what the model got wrong, and which of those mistakes were caught by the parity tests replaying Python's recorded outputs, by running on real GPUs on two machines, or by the maintainer rather than by luck. Where AI-written code had a defect, it is written down here in the same detail as the wins. Bon appétit, but mind the sodium content.

Tracks what AI helpers contributed to yapocis-rs versus the human maintainer.

## Human maintainer

The maintainer (Sean True) owns yapocis, the Python package whose kernels this repository runs, and set the direction and the design constraints of the port. The Rust code itself was written by Claude from the start; there is no pre-AI code in this repository. The maintainer's decisions (2026-10-18, before any code was written):

- The Rust code lives in a separate repository, consuming a kernel bundle that the Python package exports at build time.
- Runtime-parameterised kernels (arbitrary convolution weights) are handled by enumerating variants at build time.
- The first release covers all interface kernels plus the library wrappers.
- CUDA goes through NVRTC via `cudarc`, pinned to the CUDA 12.x bindings so the Pascal P40 on the Linux host keeps working.

Later direction and corrections are credited in the entries below.

## Contributions

### 2026-12-24 — Stamps and strips take atlases of rectangular cells (Claude Fable 5.2)

**What the maintainer asked for.** After Yapocis3's branch `feat/atlas-cell-aspect` (lexicons of long strokes in cells as wide as they need: Virtual Impressionist's `docs/DECISIONS.md`, round 7, S1): "run on yellowfin; update rustcpu and yapocis-rs to match", then "go for 1-3", the first being this commit and its merge.

**What the AI did.**
- The bundle regenerated from Yapocis3 0b90c3f (its branch with main merged in): only graphics4's three kernel sources, the manifest and the derivation fixture differ. The stamps and strips kernels take `int rows, int cols` where they took `int side`.
- The CPU port (`yapocis-rt/src/cpu/kernels/graphics4.rs`, ~45 LOC changed) follows the OpenCL text: one more int argument, the cell's center per axis, `rows * cols` texels a cell.
- `lib::stamps::stamp_boxes`, `lib::strips::ink_rows` and `quad_records` gain the cell's rows (~50 LOC with `lib::graphics`, whose `stamps` and `strips` keep their signatures and now accept `[cells, rows, cols]`). These three are public and their callers change; nothing else in the maintainer's workspace calls them.
- Tests (~190 LOC and a recorded fixture, `tests/data/rect_cells.json`, from `claude-debug/atlas_cell_aspect/make_rect_fixture.py`): on a 5 x 14 cell atlas the host arrays equal Yapocis3's bit for bit in both axis orders, the stamps match a float64 reference of the documented arithmetic on every backend, tiled and chunked drawing equals the plain kernel, straight strips draw their stamps, and an atlas of the wrong size is refused.

**Defects in AI-written code, and how each was caught.** The new test compared the fixture's bits exactly, and failed on the Linux host: a stamp with no direction divides 0 by 0, whose NaN has its sign bit set on x86 and clear on ARM, where the fixture was recorded. Caught by running the suite on that host before committing; the comparison now takes any NaN for any other, as the kernels do. The unit test inside `lib/strips.rs` was missed by the first patch (it still called the old signatures) and caught by clippy.

**Checked.** The `yapocis` crate's suite passes on this Mac (OpenCL, Metal, CPU) and on the Linux host (CUDA and OpenCL on the RTX 3080, CPU). Yapocis3's `tests/lib/graphics` passes on rustcpu with this branch's binding built in (155 passed). No parity fixture was re-recorded: the existing graphics4 cases use square cells and replay unchanged.
### 2026-12-21 — `bundle/SOURCE` at Yapocis3 #129's merge (Claude Opus 5.5)

The maintainer's "Repoint yapocis-rs": `bundle/SOURCE` names Yapocis3's merge (fc448dc) in place of its branch commit (3 lines). The merge's `src/` is the branch commit's, so the bundle is unchanged. Measured on the M4 Max the same day (Apple OpenCL, the fixture inputs recorded from c02d2e8 and fc448dc): all 115 kernel and 67 library cases are bit-identical, so the `apple-m4-max` OpenCL fixtures, recorded from the double-literal sources, still hold exactly.

### 2026-12-21 — Single-precision literals: the bundle from Yapocis3 #129, and the CPU ports follow it (Claude Opus 5.5)

**Asked:** the maintainer had Yapocis3's OpenCL and CUDA float literals suffixed with `f` ("yes, add the f suffixes", "Change cuda as well"). In Yapocis3 #129's CI, rustcpu failed: this crate read `0.25f` as an invalid weight. Offered a choice between keeping the OpenCL text as it was, splitting the PR, or a paired change here, the maintainer chose "Paired yapocis-rs change".

**What changed.**
- The bundle is regenerated from Yapocis3 `d250696`, and `SOURCE` is updated. Only the OpenCL and CUDA sources and their manifest hashes differ: every float literal ends in `f`, and convolution weights are float literals. Metal and `fixtures/derivation.json` are unchanged.
- **CPU convolve port (~40 LOC):** it reads the form of each kernel's weights from its source. A `0.25f` weight is parsed as `f32` directly (through `f64` it could round twice) and each step is computed in `f32`. A bare `0.25` keeps the `f64` step that the older sources need. A kernel that mixes the two is an error. Two unit tests cover this.
- **`hsi`, `colormath`, `graphics` ports:** the arithmetic that emulated a `double` literal is now `f32`, as the new text writes it:
  - `hsi`: `eps`, the two divisions it made double, and `adjustrgb`'s `* 100`;
  - `colormath`: `xyY2xyz`'s `Z`;
  - `graphics` and `graphics4`: the line threshold, and the blend, whose `double` and `ellipses`-only `float` versions are now one.
  - `imageops`' `1.0f : 0.0f` selects exact values, so its port is unchanged.
- **Rust convolution renderer (`lib::convolve`):** it writes `f` weights (`backend_weight_literal`) and `0.0f` for OpenCL and CUDA, and bare literals for Metal. The comparison with the bundled text accepts the suffix.

**Fixtures.** None re-recorded. They were recorded from the double-literal sources, and the float results stay within their tolerances (1e-5 kernels, 1e-4 library).

**Checked.** All on the Haswell Linux host:
- `cargo test --release -p yapocis --features rustcpu`: 89 passed against the PoCL `ocl/cpu` fixtures.
- `yapocis-rt` unit tests under CI's commonkit environment: 13 passed.
- `scripts/check-bundle.sh` against Yapocis3 `d250696`: up to date.
- fmt and clippy, with the CI features.

**Not checked.** `YAPOCIS_PARITY_EXACT=1` on the M4: Apple OpenCL's results can change in the last bits with float literals, so its zero-tolerance mode may report differences until the M4's `ocl` fixtures are re-recorded. Metal is unaffected.

### 2026-12-09 — Stamps and strips always tiled: Van Gogh's draws 50 to 150 times faster (Claude Opus 5.5)

**Asked:** the maintainer: "strip painting is very slow; look at optimizing the kernels", then "CPM".

**What Claude found.** The kernels were not the problem: they never got a tile index. `tile_index` refuses an index of more than 8 entries a shape (plus 2 a tile), and Van Gogh #3's strokes reach 36 to 169 tiles of 16 px each (Van Gogh #1's and #2's stamps 9 or more), so every pixel of a 2436 x 2424 picture tested every quad of every stroke. Measured on the captured Van Gogh #3 calls with an untracked harness in Virtual-Impressionist's `claude-debug/strips_speed/rsbench`.

**What changed (~18 LOC).** `kernel_tiling::MAX_COSTLY_ITEMS` (2^24 entries, 64 MB at most), which `Engine::draw_flat` passes to `tile_index` for stamps and strips. Tiles give the same pixels by construction; on the captured calls the tiled draw equals the plain one bit for bit on Metal and OpenCL. Strips on Metal: 1.27 s to 0.022 s (body layer), 2.19 s to 0.015 s (detail layer); OpenCL 1.23 s to 0.023 s and 2.58 s to 0.018 s. The same change is in Yapocis3 (Python), with the test that big shapes still tile. `graphics_tiles` passes on Metal, OpenCL and rustcpu.

### 2026-12-07 — Pinned Rust toolchain for the stack; sccache behind a switch, on here first (Claude Opus 5.5)

**Asked:** R4 and R5 of the coordinator's research note on Rust CI compile time; the maintainer's words: "pin the toolchain, sccache, a lighter test profile" and "CP with PRs" (the test profile is a separate change in impressionist-rs). Per the maintainer's standing rule, each system-wide choice is one switchable setting in one place.

**What changed (~52 LOC of CI YAML).**
- `.github/actions/test-env/action.yml` (~43 LOC): a `rust-toolchain` input, default `1.100.1` (the stable today's runs installed, `rustc 1.100.1 (20ddd0171 2026-11-25)` in run 47898778777), passed to `dtolnay/rust-toolchain@master`'s `toolchain` input (its documented way to take an explicit version). Bumping the stack's Rust is one edit to that default. An `sccache` input, default `"false"`: when on, `mozilla-actions/sccache-action@v0.0.11` installs sccache v0.20.1 (pinned; v0.21.0 was three days old) and the action sets `SCCACHE_GHA_ENABLED`, `RUSTC_WRAPPER=sccache` and `SCCACHE_GHA_RW_MODE`, read-write only where `rust-cache-save-if` is true (main), read-only elsewhere, for the same reason rust-cache saves only from main. The sccache steps run before rust-cache on purpose, so `RUSTC_WRAPPER` (rust-cache hashes the `RUST*` environment into its key) keeps sccache and non-sccache target caches apart. `CARGO_INCREMENTAL=0`, which sccache needs, was already set.
- `.github/workflows/ci.yml` (~9 LOC): `sccache: "true"` in `build` and `rustcpu`, and an `sccache --show-stats` step, `if: always()`, before the mtime refresh (which stays last).

**Checked.** None of yapocis-rs, impressionist-rs or plumcraft has a `rust-toolchain.toml` or an MSRV job; plumcraft declares `rust-version = "1.95"`, below the pin. impressionist-rs and plumcraft call test-env at `@main` without the new inputs, so they get the same Rust as today and no sccache.

**Verified.** actionlint on the workflow: only SC2010 in the existing `yapocis-rt under b3` step, also on main. The action parses as YAML. **Not verified:** any CI run. A pull request's run is read-only against an empty sccache, so it can show only that sccache starts and wraps rustc (all misses); hits need two runs on main after merge. That the pinned toolchain keeps rust-cache's key unchanged (same `rustc -vV`) is expected, not observed. The first main run with sccache has a new rust-cache key, so it builds cold once.

### 2026-12-07 — Rust build cache: save only from main, keep cached artifacts from aging out (Claude Opus 5.5)

**Asked:** the maintainer approved fixes R1 to R3 of the coordinator's research note on why the stack's Rust CI recompiles unchanged dependencies (impressionist-rs rebuilt all 320 of its dependencies four runs in a row on 2026-12-07), with "CP with PRs".

**What changed (~52 LOC of CI YAML).**
- `.github/actions/test-env/action.yml` (R2, ~7 LOC): a new input `rust-cache-save-if`, passed to `Swatinem/rust-cache`'s `save-if`, defaulting to `${{ github.ref == 'refs/heads/main' }}`. Pull-request caches (~850 MB each) were invisible to main and could evict main's cache. An input rather than a hard-coded value so impressionist-rs and plumcraft, which use this action at `@main`, keep working unchanged and can override it.
- `.github/workflows/ci.yml` (R1, R3, ~45 LOC): a last step, `if: always()`, in `build` and `rustcpu` that touches every direct child of `target/*/deps`, `target/*/build` and `target/*/.fingerprint` (and `bindings/python/target` in `rustcpu`), skips missing folders and never fails the job. `rustcpu` now caches `bindings/python`'s own target folder too (`rust-cache-workspaces: . / bindings/python`): it has its own `[workspace]` and target, so its dependencies were compiled from nothing every run.

**Checked against rust-cache's source (v2, `src/cleanup.ts`, `restore.ts`, `save.ts`).** The pre-clean on a restore that is not a full match deletes a direct child of a profile's `build`, `.fingerprint` and `deps` when `fs.stat` (symlinks followed) says its mtime is over a week old; that is what the step touches. The note proposed `touch -h`, which would date a symlink itself, not what `stat` reads; the step uses `touch -c` (follows links, creates nothing). In practice those folders hold no symlinks, so the difference is correctness, not effect. `save-if` is read as a lowercased string, empty meaning true.

**Verified.** actionlint on the workflow: one warning, SC2010 in the existing `yapocis-rt under b3` step, also present on main. Both files parse as YAML. The touch script was run on a fake target tree (four entries, a dangling symlink not created) and on an empty folder (exits 0) on macOS; CI runs it with GNU find and touch. **Not verified:** that the touch stops the week-old purge (no cache entry is a week old yet; that needs a lockfile change on main more than a week after the last main run), and that cargo does not treat touched registry dependencies as dirty (watch a later main run's "Compiling" lines).

### 2026-12-07 — `bundle/SOURCE` at Yapocis3 #126's merge (Claude Opus 5.5)

The maintainer's "M all, bottom-up, repointing the pins": `bundle/SOURCE` names Yapocis3's merge (2b37711) in place of its branch commit (3 lines).

### 2026-12-09 — strips: atlas cells bent along paths (Claude Opus 5.5)

**Asked:** Virtual Impressionist's F6, bent brush strokes. The maintainer chose a kernel beside `stamps` ("Yes." to a variation) and the whole chain through to PlumImpress (round 4 of VI's `docs/DECISIONS.md`); Yapocis3 #127 adds the kernel.

**What Claude did.** The bundle re-exported from Yapocis3's `feat/strips` (`bundle/SOURCE`; only graphics4 changed). The port: `lib/strips.rs` (~215 LOC: strip rows to per-stroke quads with f64 affine maps rounded to f32, `ink_rows`, `strips_from_stamps`), `Engine::strips` and `Graphics4::strips` in `lib/graphics.rs` (a `quads` array passed whole beside the atlas, ~95 LOC), the CPU kernels in `yapocis-rt` `cpu/kernels/graphics4.rs` (~100 LOC). Tests: `tests/graphics_tiles.rs` gains two. Tiled and chunked strips equal plain bit for bit, and straight strips draw their stamps within 5e-5, on Metal, OpenCL and rustcpu. `lib::strips` packs Yapocis3's recorded rows bit for bit in both axis orders; the fixture is `tests/data/strips_quads.json`, written by the untracked `claude-debug/strips/make_quads_fixture.py` and stored as bit patterns, since JSON float parsing needn't round-trip. Two defects in that test were found by running it: the fixture first wrote strokes as nested lists, and colours went per stroke where stamps were drawn.

**Not checked:** CUDA (no CUDA on this Mac). `cache::tests::hash_is_what_was_asked` fails outside commonkit's test-run harness, with or without this change; the other 111 tests of `yapocis` and `yapocis-rt` pass with metal, ocl and rustcpu.

### 2026-12-07 — Round shapes over screen tiles, and stamps (Claude Opus 5.5)

**Asked:** the maintainer's "OK. Time to integrate." for Virtual Impressionist's brush-dab pointillism, carried from Yapocis3 (88bfead) into the Rust runtime.

**What Claude did.** The bundle re-exported from Yapocis3's `feat/graphics-tiles-round` (`bundle/SOURCE`; `scripts/check-bundle.sh` reports it up to date): rects, circles and ellipses over the screen-tile index, and graphics4's `stamps`. The port: `lib/graphics.rs` and `lib/kernel_tiling.rs` route the round shapes through the tiles (~180 LOC changed), `lib/stamps.rs` (~78 LOC) packs rows and atlas for `Graphics::stamps`, and the CPU kernels (`yapocis-rt` `cpu/kernels/graphics.rs`, `graphics4.rs`, ~115 LOC). Tests: `tests/graphics_tiles.rs` extended (~140 LOC); 4 pass. `cargo clippy -D warnings` on this Mac reports four findings in `yapocis-rt/src/device.rs`, a file this change doesn't touch; not investigated.

### 2026-12-06 — Shapes drawn over screen tiles, in chunks (Claude Opus 5.5)

**Asked for.** Draw Shapes spent 41 s of a 49 s Pointillism render drawing 394,448 small triangles: every pixel's work item looped over every triangle. The maintainer: "This seems like time to fold in the bounding box optimization?" (#29's box skip was already in, and only made each test cheaper), then "do the tiling in yapocis3 and yapocis-rs", and, correcting the plan, "draw shapes should run in batches, not in single call per shape … Run in chunks, not the whole list at once."

**What changed.** The bundle is regenerated from Yapocis3's `feat/graphics-tiles` (`lines_tiled`, `triangles_tiled`, `mesh_triangles_tiled` and their `_res` aliases on OpenCL, Metal and CUDA; only the graphics sources, `manifest.json` and `fixtures/derivation.json` changed). The CPU backend gets the same kernels (`Tiles`, `for_each_shape` in `cpu/kernels/graphics.rs`, shared with `graphics4.rs`, ~150 LOC): a pixel iterates over its tile's shape list instead of all of them, with the same coverage and blend. `lib::kernel_tiling` (~220 LOC with tests) builds the index as Yapocis3's Python does, and `Engine::draw_flat` (~160 LOC in `graphics.rs`, `kerneldraw.rs` now calls it) draws lines, triangles and mesh triangles from 64 shapes in chunks of 16,384, each over its own index, a host image uploaded once and read back once; `Engine::set_tiling` / `KernelDraw::set_tiling` (`Tiling::plain()`) draw as before. Tests: `tests/graphics_tiles.rs` (~190 LOC) compares plain against tiled and chunked drawing bit for bit on every backend opened (rustcpu, Metal, OpenCL on the M4), Graphics1, Graphics4 and the KernelDraw4 display list, with off-image, big and (RGBA) non-finite shapes.

**Checked.** The new tests pass; tier 0 (`yapocis`, `yapocis-rt`, rustcpu) 98 of 98; clippy with `-D warnings` and fmt clean. With impressionist-rs built against this branch (`--config .cargo/siblings.toml`), its exactness replay (10 cases, Metal and OpenCL) has 0 outputs differing, and PlumImpress's replay of every exact case this Mac holds passes (165). Draw Shapes on the Pointillism touches: 12.4 s to 0.48 s on OpenCL, 13.3 s to 0.46 s on Metal, identical pixels (measured through Yapocis3's Python wrapper, which this port follows).

**Merged after Yapocis3.** `bundle/SOURCE` names Yapocis3 #124's merge (3c65b86); `scripts/check-bundle.sh` against yapocis-tools there reports the bundle up to date. Yapocis3's CI ran its rustcpu job against this branch's 8341e73 and passed.

**Defects caught before commit.** A stray closing brace from a scripted edit of `kerneldraw.rs` (the compiler); an empty index (every shape of a chunk off the image) would have uploaded a zero-length buffer, so such a chunk now draws nothing, as the kernel would (found reading the code); the first plan duplicated each tile's shape data and was replaced by an index of shape numbers, which also let numbax pass the index by.

### 2026-12-02 — float2 and float4 parameters: the bundle's `lanes`, measured per vector (Claude Opus 5.5)

Yapocis3's B24 (its PR #121) makes `float2`/`float4` interface parameters work: `(..., 2)`/`(..., 4)` float32 arrays, one vector per kernel element, with sizes, `out_like` shapes and dispatch counting vectors. Its first version had the bundle refuse such parameters, because this crate would size them in floats. The maintainer: "Either yapocis-rs works or we have to back out the vector change", and, while it was being done, "yapocis-rs must move to keep comparable performance with yapocis".

**What the AI did (~70 LOC, plus a test and its fixture):**
- `ParamEntry.lanes` (`yapocis-bundle`): read as 1 when absent and left out when 1, so every existing bundle, the vendored one included, is unchanged; `schema_version` stays 1.
- `derive::element_shapes`: a vector argument's shape without its last axis (checked against the lane count, else `DeriveError::Lanes`). `Program::call` measures arguments through it, so dimension parameters, `dispatch_size` and the default global size count vectors; `derive_args` gives a vector `out_like` its lane axis back. It works in place and returns at once for a kernel without vector parameters.
- `tests/vectors.rs` with `tests/data/vectest`, Yapocis3's own bundle of its B24 test interface (`yapocis-tools bundle --project-only`), so the two agree on `lanes`: CPU ports registered through `cpu::kernels::register`; float4 → float and float2 → float2 kernels on every backend present; a wrong last axis is refused. It fails without the change (Metal's `lane_sum` returned shape `[1, 4]` for `[1]`).

**Checked:**
- M4 Max: fmt, clippy (workspace, `rustcpu,ocl,metal`, `-D warnings`), the Python bindings' clippy, hash gates; `yapocis-bundle` 10, `yapocis-rt` (release, Metal + OpenCL + CPU) 23, `yapocis` (release, `rustcpu,metal,ocl`) 78 passed. Yapocis3's bundle from the B24 branch leaves `scripts/check-bundle.sh` "up to date".
- The Linux test host: `tests/vectors.rs` with `cuda,ocl,rustcpu` on an RTX 3080, an RTX 3060 and a Tesla P40 (each card's CUDA and OpenCL, or the host's CPU OpenCL beside the P40): passed.
- Call overhead (`demo.sum` on 16 floats, best of 5 × 20,000 calls, the two builds alternated three times): CPU 0.45–0.47 µs either way; Metal 93.7–101.4 µs and OpenCL 402–418 µs with the two builds overlapping. A first, unalternated run showed the branch 7–18 µs slower on the GPU backends; alternating showed that was run-to-run variation. Script: `claude-debug/vector_params_call_overhead.rs` (untracked).

### 2026-12-02 — The graphics fix brought onto main; the bundle from Yapocis3 00db57b (Claude Opus 5.5)

The maintainer asked to merge Yapocis3 #112, this repository's #29 and impressionist #89 together. After Yapocis3 #113 and #112 landed (`00db57b`), main was merged into this branch. The kernel sources merged without conflict (graphics from this branch, colorspace from main); only `bundle/SOURCE` and AI.md conflicted. `SOURCE` takes main's text (the test host unnamed) with `ref` at `00db57b`. `scripts/check-bundle.sh`, rendering with Yapocis3 at `00db57b`, reports the merged bundle up to date.

### 2026-11-30 — The colour branch brought onto main, and its bundle regenerated (Claude Fable 5.2)

**What the maintainer decided.** Card 20A of the decisions of 2026-11-30, and "start 20A once 114 is merged": the colour branches are merged with what main now holds, the bundle is regenerated, and the two colour pull requests merge, this one first.

**What the AI did.** Merged main into `feat/colorspace-kernels`. Three conflicts:

- `bundle/SOURCE`: both sides had rewritten it. The bundle itself was regenerated from Yapocis3 `32a3c8c` (that repository's colour branch merged with its main after #114) and the note rewritten for it: main's bundle plus the three `colorspace` sources, the interface's manifest entry and its derivation cases. `scripts/check-bundle.sh` against that checkout reports it up to date.
- `tests/libs.rs`: the imports. The colour tests now open devices through `common::open`, as main's do, so a software stand-in is left out when the CPU backend is compiled in.
- This file: both sides had added entries at the top. All are kept, main's first.

**Checked.** `cargo fmt --check`, clippy with `-D warnings` (workspace and the Python binding), the hash gates. Tests with the bundle and both sets of changes together: M4 Max (rustcpu, OpenCL, Metal) 99 of 99; the Linux test host (rustcpu, NVIDIA OpenCL, CUDA, one test at a time) 100 of 100.

### 2026-11-30 — Private project names out of the tracked files (Claude Opus 5.5)

**What the maintainer decided.** Follow-up card 6A: "Replace them in one pull request after #32 to #34 merge", for the lines of this public repository that named private projects.

**What the AI did.** Every tracked line naming a private project, a private host or a home path was reworded to a role: "the research software" (its Python engine, its Rust engine, its kernel companion), "an application built on it", or "an embedding project's bundle" where a sentence is about the mechanism. The maintainer's quoted words are kept, with a private token inside a quote replaced by a bracketed role. Comments, docs and metadata only: 68 lines added and 75 removed across 15 files (`git diff --cached --numstat`, this entry left out):
- `AI.md` (32 lines): every entry kept with its meaning; only the names changed.
- `.claude/skills/test-affected/SKILL.md` (4 added, 10 removed): it names only public repositories, says a private repository's copy adds that repository's own rules, and drops the private companion-to-engine rule, which belongs in the private copies. `affected.py` is unchanged.
- `README.md` (6/7), `claude-debug/MISSING_INTERFACES.md` (7/7), `claude-debug/PERF_RUSTCPU_LINUX_HOST.md` (2/2), and the test-env action's header comment (3/3).
- Doc comments in `bindings/python` (`Cargo.toml`, `src/lib.rs`), `npexact` (`lib.rs`, `order.rs`, `random/mod.rs`, and the crate description in `Cargo.toml`), `yapocis-rt`'s `cpu/kernels/mod.rs`, and `yapocis`'s `lib/pil.rs` and `tests/truetrace_stages.rs` (14/14).

**Left as is.** The maintainer's public GitHub account in URLs that builds and CI fetch (`Cargo.toml`, `Cargo.lock`, `ci.yml`, `bundle/SOURCE`, the test-env usage line), and in the public links of `README.md`, `CLAUDE.md` and an earlier entry here: it names a public account, not a private project.

**Checked.** Both private-name searches over the tracked files find only those URLs; `cargo fmt --all --check`; clippy `-D warnings` on the workspace (`yapocis/ocl,yapocis/metal,yapocis/rustcpu`) and on `bindings/python`. No tests were run, since no code changed.

### 2026-11-30 — The shared CI set-up: no PoCL, and a failed package download stops the job (Claude Fable 5.2)

**What the maintainer decided.** Two follow-up cards, answered "3B" and "4A": "Remove it, and move any job that used it to rustcpu" (PoCL in the shared CI set-up) and "Fix the action now: a failed download fails that step, and nothing empty is cached" (B1).

**What the AI did.** `.github/actions/test-env/action.yml` (~70 LOC replacing ~25):
- `pocl-opencl-icd` is off the package list. No job needed moving: the AI read every workflow in the seven repositories that use the action, and each one already runs the CPU backend (`rustcpu`), or no kernel at all.
- The third-party apt cache action is gone. The action now runs `apt-get update` and a download-only install into a folder (each tried three times), installs from those files with `apt-get install <files>`, checks with `dpkg-query` that every package is installed, checks OpenBLAS's two links, and only then saves the folder as the cache. A cache hit installs from the folder with no network; if that fails, it downloads again. The key holds the runner image's version.
- The OpenBLAS link workaround is removed: it existed because the old cache restore copied files without running the package's install script, and apt now runs it.
- `BUGS.md` B1 moved to Fixed; issue #35 filed on the maintainer's word ("File all four").

**What the first CI run showed.** The cause of B1: the runner image's package index was stale. After `apt-get update` the same package resolves to a newer build (`…ubuntu1.2`, where the 404 was for `…ubuntu1.1`) and all 13 files download. The old cache action did not refresh the index.

**Defects in the AI's own work, each caught by a CI run.** The first version installed the downloaded files with `apt-get install --no-download <files>`. apt copies local files through its fetch step, which `--no-download` forbids, so both jobs failed with "Unable to fetch some archives". The second used `dpkg -i`, which cannot order an upgrade: one downloaded package replaces a library already on the image and "breaks" the older build of its sibling, so dpkg refused it. The install is now `apt-get install <files>` without `--no-download`: apt orders it, and uses the network only for a dependency that is in neither the folder nor the image.

**A third, found by re-running the green run to exercise a cache hit.** The cache was restored and the job passed, but apt fetched 10 of the 13 packages from the mirror again: for a build its index knows, it preferred the mirror to the named file. The folder is now also given to apt as its archive cache (`Dir::Cache::archives`), so those are taken from it.

**Checked.** The action's YAML parses and its script passes `bash -n`. The real check is this pull request's own CI, which runs the action from the branch in two jobs (`build` and `rustcpu`); both must pass before this merges.

**Not checked.** The other six repositories use the action at `@main`, so they first run it after the merge.

### 2026-11-30 — PoCL is a software stand-in: the default device falls back to the CPU backend (Claude Fable 5.2)

**What the maintainer asked for.** Asked whether to re-record PoCL's FFT fixture on the Windows VM (the previous entry but one left it stale), the maintainer answered: "Do not bother with PoCL -- revert to rustcpu if PoCL is the only OpenCL available."

**How the AI read it.** Two things: PoCL's fixtures are not re-recorded again, and a machine whose only OpenCL is PoCL should get the CPU backend. The library already had that pass-over for Windows' software renderer (WARP), so PoCL joins it. One part is the AI's interpretation and not the maintainer's words: asking for OpenCL by `YAPOCIS_BACKEND`, or for the device by `YAPOCIS_DEVICE`, still opens PoCL, as it does WARP.

**What the AI did.**
- `yapocis-rt` (~100 LOC with tests): `is_pocl_version` recognises PoCL by the driver's version string ("OpenCL 3.0 PoCL 7.2 ...", "OpenCL 1.2 pocl HSTR: ..."); its device names vary ("cpu", "pthread-<the CPU's name>"), so names are not used. `OclDevice::open` marks WARP and PoCL devices; `preferred_device` never prefers one while another device exists (a vendor's CPU runtime now wins over PoCL); `Device::default` passes one over for a later backend. `Device::is_software_renderer()` is public.
- Tests (~70 LOC, 25 removed): every test file opens devices through `tests/common`'s `open`, which leaves a stand-in out when the CPU backend is compiled in; four files had their own copies of that loop. Unit tests for the choice, and one test that runs where PoCL is installed and checks the real driver's strings reach the flag.
- Words: the README, `CLAUDE.md`, `bundle/SOURCE` and the two stale-fixture comments no longer say PoCL's fixtures will be re-recorded.

**Checked.** M4 Max (`rustcpu`, `ocl`, `metal`): 97 passed, 0 failed; clippy `-D warnings` under three feature sets and for `bindings/python`; fmt clean. Linux test host, where PoCL sits beside NVIDIA's driver and Intel's CPU runtime: `rustcpu`, `ocl`, `cuda`, one test at a time: 98 passed, 0 failed, the PoCL test among them (the driver's version string marks its device, and OpenCL's default there stays the NVIDIA card).

**Defect in the AI's own work.** One `use` was left unused after the test helpers moved; clippy caught it.

**Not checked.** A machine whose only OpenCL is PoCL. The Windows VM was not used.

**Left as it is.** PoCL's fixtures are still what the CPU backend's parity tests replay, with two of them now permanently stale and skipped. A reference for the CPU backend that does not come from PoCL is a question for the maintainer.

### 2026-11-30 — The Linux test host's name out of the tracked files; BUGS.md started (Claude Fable 5.2)

**What the maintainer asked for.** Two decisions from the same set. On the host's name in this public repository's files: "Replace the name in the tracked files in one pull request (the git history keeps the old text)" (the option chosen). On the CI set-up step that kept an empty package cache: "Record it as a bug on the Rust library, where the step lives" (the option chosen).

**What the AI did.**
- The name appeared 45 times in three tracked files (this ledger 27, `CLAUDE.md` 2, the performance report in `claude-debug/` 16) and in that report's file name. Each is now "the Linux test host"; inside the maintainer's quoted words the replacement is in square brackets. The report is renamed `claude-debug/PERF_RUSTCPU_LINUX_HOST.md`. Two untracked scratch names that contained the host's name are written `perf_<host>_run.sh` and `claude-debug/perf_<host>/`. `bundle/SOURCE`'s one occurrence went in the previous entry's change. Nothing else changes: no number, date or finding in any entry.
- `BUGS.md` (new, at the root: there is no `docs/` folder): B1, the `test-env` action saving an empty apt cache after a failed download and failing one step later. Recorded, not fixed.

**Defect in the AI's own work.** The first pass put "the" twice in one quotation and left three sentences starting with a lower-case "the"; found reading every replaced spot, and corrected before the commit.

**Also changed.** Two of the edited lines named private projects as well; those names are replaced on those two lines ("the research software's Rust engine", "an application built on it"). Found by the private-strings check on the added lines, before the push.

**Not done.** Git history still holds the old text, as the decision says. The untracked scratch files keep their names. Other lines of the tracked files that name private projects were not part of this decision and are untouched; the maintainer has been asked about them.

### 2026-11-30 — Three tests that failed on NVIDIA: the bundle from Yapocis3 #114, the CPU port's DFT, fixtures (Claude Fable 5.2)

**What the maintainer asked for.** `simplex_matches_gpu`, `fft_paths_match_gpu` and `cpu_filters_match_gpu_backends` failed on the Linux test host (RTX 3080), on main as well as on the colour-space branch. Asked what to do, the maintainer picked the option "Fix them now, before the colour pull requests merge".

**What the AI found.** None of the three was a defect of this library's own code; each was in a kernel it vendors, and each was fixed in Yapocis3 (#114):

- **`simplex_matches_gpu`:** NVIDIA's OpenCL compiler indexes `constant float3 grad3[]` with the wrong stride. Found on the card with pyopencl and the bundled `simplex.cl`: build options and the gradient hash were ruled out, and declaring the table `float4` made the output agree with Apple's OpenCL (worst 0.0014, beside simplex boundaries).
- **`fft_paths_match_gpu`:** the DFT path's angle was a float32 product reaching n squared. Against float64, on values near 500, it was off by 0.04 at 1,000 samples on Apple OpenCL and in this library's CPU port, 0.12 on Metal and NVIDIA OpenCL, 0.02 on CUDA. The test's own comment already excused Metal for it. The CPU port was a faithful copy of the defect.
- **`cpu_filters_match_gpu_backends`:** CUDA's `filterImage3` took 12-byte pixels where OpenCL and Metal take 16, and the test gives every backend 16.

**What the AI did.**
- The bundle regenerated from Yapocis3 `0e85b8e` (its branch `fix/nvidia-kernels`): five sources change (`ocl/simplex.cl`, `ocl/fft.cl`, `metal/fft.metal`, `cuda/fft.cu`, `cuda/anisodiff.cu`), with their manifest hashes and the manifest's yapocis version (1.2.0). `scripts/check-bundle.sh` passes against that tree.
- `yapocis-rt/src/cpu/kernels/fft.rs` (~10 LOC): the DFT keeps `index * k mod n` in integers, as the kernels now do.
- `tests/cpu_signal.rs`: `fft_paths_match_gpu` holds every backend, Metal included, to the DFT sizes, at an absolute 0.001 where it allowed 0.002 plus 0.2 % of the value (which on values near 500 was 1.0).
- Fixtures re-recorded where the kernels' output changes, and nowhere else: `fft.analysis` on Metal and Apple OpenCL (M4 Max) and on CUDA and NVIDIA OpenCL (RTX 3080), where only `spec_seq` moves (by up to 0.05); `simplex.all` on NVIDIA OpenCL, where only `noise3d` moves. Each new file was compared with the old one array by array before it was copied in; the index entries are unchanged.
- `bundle/SOURCE`: the new ref and what was re-recorded. The line edited there named the Linux test host; it now says "the Linux test host".

**Not re-recorded: PoCL's `fft.analysis`.** The CPU backend replays PoCL's fixtures, recorded on the Windows VM from the old kernel, and its `spec_seq` is now stale. `tests/processing.rs` checks only the shape of `spec_seq` against that file, by its SHA-256, so the comparison comes back by itself when the file is re-recorded (the same arrangement as the stale Mandelbrot fixture in `tests/parity.rs`, ~30 LOC). In the meantime the CPU port's DFT is held to the GPUs by `fft_paths_match_gpu` at 512 and 1,000 samples. Re-recording on the Windows VM is the maintainer's call.

**Checked.** M4 Max (`rustcpu`, `ocl`, `metal`): `cargo nextest run --release -p yapocis -p yapocis-rt`, 93 passed, 0 failed; fmt, clippy `-D warnings` (workspace and `bindings/python`), `cargo doc` with warnings denied, the hash gates and `check-bundle.sh` clean. Linux test host (`rustcpu`, `ocl`, `cuda`, one test at a time because the card is shared): 94 passed, 0 failed, the three above among them. Yapocis3's new tests on the `rustcpu` backend, with the Python binding built from this branch: 59 passed.

**Defects in the AI's own work.** The first run after the bundle change failed `fft_paths_match_gpu` at 512 samples: the CPU port had not been changed yet (an edit was refused because the file had not been read, and the test run went ahead in the same step). The stale PoCL fixture was found by the test, not foreseen in the plan as more than a question.

**Not done.** Three more `simplex3d` defects the probe showed (Metal and CUDA leave voxels unwritten; OpenCL, and so the CPU port, store x and y transposed relative to the documented volume) are recorded in Yapocis3's `docs/BUGS.md` as B21 to B23. `simplex_matches_gpu` holds the CPU to OpenCL only in 3-D (its comment already said Metal's 3-D output differs; B21 is why), and the CPU port shares OpenCL's layout, so the test does not see them.

### 2026-11-30 — colorspace: HLS, Lab, Luv, YCrCb and the sRGB curve, and the bundle from Yapocis3 41f908d (Claude Fable 5.2)

**What the maintainer asked for.** "Build the yapocis kernels you need on a dev branch", after "Don't use opencv for color Conversion. Use the yapocis wrappers" for software built on yapocis. The Python side is Yapocis3 branch `feat/colorspace-kernels` (its PR #113); this is the Rust side, on a branch of the same name.

**What the AI did.**

- **The bundle** is regenerated from Yapocis3 `41f908d`, a branch commit, not yet on its main. The only changes from `bf9a0b8` are the three `colorspace` sources, the interface's manifest entry and derivation cases, and the manifest's yapocis version (1.1.0 to 1.2.0). `bundle/SOURCE` should move to the merge commit if that PR is merged in a way that drops `41f908d`.
- **The CPU port** (`yapocis-rt/src/cpu/kernels/colorspace.rs`, ~250 LOC): the 18 kernels in single precision with the OpenCL literals digit for digit. `hsi.rs`'s `planar` and `interleaved` helpers are shared with it (`pub(super)`).
- **The wrapper** (`yapocis/src/lib/colorspace.rs`, ~100 LOC): `lib::ColorSpace`, mirroring Python's, with one work item per pixel for the image forms.
- **Tests** (~320 LOC): `cpu_pixels.rs` compares the CPU port with every GPU backend on this machine, forward and inverse, and round-trips it; `libs.rs` checks every backend against the published values of the named colours, round trips, planes against images, the copied fourth channel, and the sRGB curve against the definition in f64.
- **Parity fixtures:** `colorspace`'s 18 cases recorded on Metal and Apple OpenCL (M4) and on CUDA and NVIDIA OpenCL (RTX 3080), 72 files. `--parity` rewrites every case of a device, so the interface was recorded alone and merged in with a new `scripts/merge-parity-cases.py` (~45 LOC; `CLAUDE.md` says how). No existing fixture was rewritten. The PoCL set (`ocl/cpu`) has no `colorspace` cases.

**Verification.** On the M4 MacBook: fmt, clippy (`ocl,metal,rustcpu`, and the Python binding) and `cargo doc -D warnings` clean; `cargo nextest run --release -p yapocis -p yapocis-rt --features yapocis/rustcpu,yapocis/ocl,yapocis/metal` 95 passed; `yapocis-bundle` 10 passed; `scripts/check-bundle.sh` and `scripts/check-hash-gates.sh` pass; Yapocis3's `test_colorspace.py` passes on rustcpu through a binding built from this branch. On the Linux host (RTX 3080, CUDA and NVIDIA OpenCL): the two new tests and `parity_with_python_outputs` pass; the same run with `rustcpu,ocl,cuda` was 91 passed, 5 failed (below).

**Investigated: the five Linux failures are not this change's.** Two (`vgg16_cpu_matches_gpu_backends`, `xyy2xyz_with_zero_y_is_zero`) were CUDA out-of-memory errors from twelve tests sharing a card other processes were using; both pass run one at a time. Three fail the same way on main (`82e6bcb`) run one at a time: `cpu_filters_match_gpu_backends` (`anisodiff.filterImage3` against CUDA: 0.997 where the CPU gives 0), `fft_paths_match_gpu` (NVIDIA OpenCL, 137 of 2000 values, worst 0.08) and `simplex_matches_gpu` (NVIDIA OpenCL, nearly every value). They are not fixed here and not yet recorded as issues.

**What is not bit-equal.** Lab, Luv and the sRGB curve call each device's own `pow` and `cbrt` (the CPU port: Rust's `powf` and `cbrt`). Replaying Apple OpenCL's fixtures through the CPU port (`YAPOCIS_CPU_REFERENCE=ocl/apple-m4-max`) matches 13 of the 18 `colorspace` cases at the fixtures' 1e-5 tolerance; the five Lab and Luv forward cases differ by up to 0.00011 on a scale of 100. `cpu_pixels.rs` therefore compares them at 2e-4 (Lab) and 4e-4 (Luv), the tolerances Yapocis3's tests use against the float64 formulas.

**Defects in the AI's change, caught by clippy.** `hue_ramp` was written `.max(0.0).min(1.0)`, which clippy's `manual_clamp` rejects; it is kept, with an allowance, because `clamp` would pass a NaN on where OpenCL's `fmin(fmax(x, 0), 1)` gives 0. Two test literals had trailing zeros clippy counts as excess precision. The first clippy run stopped at the first of these and the test run alongside it had already passed, so the second was found only on the rerun.

### 2026-11-23 — commonkit 0.3 (Claude Opus 5.5)

**What the maintainer asked for.** "Move" the private repos to commonkit 0.3, one branch each, stopping at pull requests, after "Release commonkit" (0.3.0 adds `prune_folder`).

**What the AI did.** `commonkit = "0.3"` in the workspace's `Cargo.toml`, and `cargo update -p commonkit --precise 0.3.0` (the lockfile's commonkit entry only). One commonkit in the build (`cargo tree -i commonkit`). Between 0.2.0 and 0.3.0 commonkit changed its test harness's isolation check (0.2.1) and added `prune_folder`; no store layout, key or digest changed.

**Verification.** The repository's gate on the M4 MacBook, each suite in a fresh run folder (b3): fmt and clippy (ocl, metal) clean; `cargo test -p yapocis-bundle -p npexact` 38 passed; `cargo test --release --features yapocis/ocl,yapocis/metal` 132 passed; `cargo test --release -p yapocis --features rustcpu` 75 passed; none failed. Not run: the Linux host's CUDA and NVIDIA OpenCL suites.

**Defect in the AI's change, caught by CI.** The first commit missed two places: `bindings/python/Cargo.lock` (its own lockfile, outside the workspace) still named commonkit 0.2.0, and `scripts/check-hash-gates.sh` still asked for one commonkit 0.2.x there. The `build` job failed at the hash gates step (`hash gate: bindings/python has 0 commonkit v0.2 lines, want 1`); the local gate run had not included that script. Fixed by the controller (Claude Fable 5.2) on 2026-11-24 when asked to merge: the binding's lockfile moved to 0.3.0 and the gate asks for 0.3.x; `scripts/check-hash-gates.sh` then printed `hash gates: ok` on the Mac.

### 2026-11-20 — Graphics: zero-area triangles draw nothing, and shapes outside a pixel's reach are skipped (Claude Opus 5.5)

**What the maintainer asked for.** The Yapocis3 change below ("1,2": the zero-area triangle fix and the bounding-box early-out), with "Remember to test on rustcpu backend as well", then CUDA.

**What the AI did.** Yapocis3 `aebc713` (branch fix/graphics-bbox-triangles) makes the OpenCL, Metal and CUDA `triangles` kernels skip zero-area triangles, which they drew as a line across the image, and makes `lines`, `triangles` and `mesh_triangles` skip a shape when the pixel is outside its widened bounding box. Here:
- The CPU port (`yapocis-rt/src/cpu/kernels/graphics.rs`, shared with `graphics4`, ~34 LOC): `line` returns `Skip` outside the line's box widened by threshold, antialiased edge and a pixel; `triangle` skips zero `signex(v1, v2, v3)` and its box; `mesh_triangle` its box. rustcpu drew the same stray line as the GPU kernels, since it follows the OpenCL text.
- The bundle re-exported from `aebc713`: the six graphics sources and their manifest hashes, plus `yapocis_version` 1.1.0 -> 1.2.0 (vendored, not counted); `SOURCE` updated. `scripts/check-bundle.sh` against that ref: up to date.

**Defect in AI-written code, caught in review.** The first version of the box test folded each bound from `f32::INFINITY`, so a primitive whose coordinates were all NaN was skipped, where OpenCL's `fmin(NaN, NaN)` is NaN and its comparisons false (not skipped). Caught by the AI rereading the port before any test ran; the bounds now nest `min`/`max` as the kernels nest `fmin`/`fmax`.

**Checked.** With a `yapocis_rs` wheel built from this port (impressionist-rs's bindings, `--config .cargo/siblings.toml`): Graphics1/Graphics4 lines, triangles and mesh triangles drawn before and after on rustcpu change no pixel except degenerate triangles, which now equal numbax's (empty) output; the same holds on Metal, OpenCL, CUDA and NVIDIA OpenCL for Yapocis3's kernels. Here, tier 1 (`test-affected`, rustcpu, ocl, metal on the M4 MacBook): 92 of 93 passed, graphics1/graphics4/kerneldraw/paths parity included, against the existing fixtures. On the Linux test host, a fresh clone with this change: `cargo test --release -p yapocis -p yapocis-rt --features yapocis/cuda,yapocis/ocl,yapocis/rustcpu`: graphics1/graphics4/kerneldraw parity pass on CUDA and NVIDIA OpenCL (RTX 3080); three CPU-vs-GPU comparisons fail, `cpu_filters_match_gpu_backends` (anisodiff.filterImage3 against CUDA: element 2781, got 0.997, want 0), `simplex_matches_gpu` and `fft_paths_match_gpu`, and fail the same way on a fresh clone of main without this change, so they predate it; not investigated further. rustcpu's own speed-up on 10,000 shapes at 1624x1620: lines 3.3-3.7x, mesh_triangles 2.4-3.8x, triangles 0.9-1.2x; rustcpu still takes 7-12 s there, where numbax, which scans each shape's box, takes 0.015 s.

**Investigated and ruled out.** The one tier-1 failure, `yapocis-rt cache::tests::hash_is_what_was_asked`, fails the same way with this change stashed. `affected.py` makes the run folder with `mktemp -d` under macOS's `/var`, a symlink to `/private/var`, and commonkit's `check_isolated` reports the store root `/var/.../store` "not inside" `COMMONKIT_TEST_RUN`; with the run folder given as its real path the test passes. Not fixed here.

### 2026-11-13 — test-env runs the apt packages' install scripts after a cache restore (Claude Opus 5.5)

**What the maintainer asked for.** "yapocis-rs: yes" to the proposed fix, after the research software's Rust engine's first CI run failed to link.

**What the AI did.** The research software's Rust engine's CI (PR #64 there) failed with `unable to find library -lopenblas`, on a run whose apt step was a cache hit. `awalsh128/cache-apt-pkgs-action` restores package files but runs no install scripts by default, and libopenblas-dev's `libopenblas.so` is an update-alternatives link made by its postinst. `.github/actions/test-env/action.yml` now sets `execute_install_scripts: true` and bumps the cache `version` to 3, since the scripts are cached only from a fresh cache (~6 lines). The cause is inferred from the log (cache hit, then the missing link), not confirmed on a runner; the Rust engine's rerun is the check.

**That fix was incomplete (same day).** The Rust engine's rerun passed, and the AI reported it as confirming the fix; it didn't: the version bump made that run a cache miss, a real install. The next cached runs (#39 in an application built on it, #88 in the research software's Python engine) still failed with `-lopenblas`. Their logs showed the install scripts do run after a restore, but libopenblas-pthread-dev's postinst fails creating a slave link into `cmake/openblas/`, a folder the restore doesn't make, so `libopenblas.so` is never linked. test-env now makes `libopenblas.so` and `libopenblas.so.0` from `openblas-pthread/` where they're missing, then runs ldconfig (~16 lines). The next cached run in each repo is the check.

**Defect in AI-written code.** The test-env action, written earlier the same day, cached apt packages without their install scripts; caught by the research software's Rust engine's CI.

### 2026-11-13 — test-affected: run the tests a change can reach, in tiers (Claude Opus 5.5)

**What the maintainer asked for.** Test tooling for Claude Code across the Python and Rust repos, whose suites had grown to hours; then "Add to each repo".

**What the AI did.**
- `.claude/skills/test-affected/` (SKILL.md, `affected.py`, ~300 lines of Python, stdlib only): maps `git diff` against `origin/main` to the tests that can see it, as one command per suite.
  - Rust: the changed packages plus every workspace package that depends on them (normal, dev or build), from `cargo metadata`. A root `Cargo.toml`, `Cargo.lock`, toolchain or nextest config change selects everything.
  - Python: test files that name a changed kernel, interface or module (`grep_stem`), or explicit `[[python.map]]` rules.
  - Each run gets a fresh `COMMONKIT_TEST_RUN`/`STORE_ROOT`/`MARK_DIR`, as CI does, and md5 only (b3 again when hashing or the store changed).
  - Tiers: 0 after each edit, 1 before a commit, 2 the repo's documented gate, run in the background.
- The same SKILL.md and `affected.py` are in plumcraft, yapocis-rs, Yapocis3 and the research software's Rust engine; a change goes to all four.
- Here: `.test-affected.toml` (tier 0 rustcpu, release; tiers 1 and 2 add `ocl`+`metal` on macOS and `cuda`+`ocl` on Linux; `pkg/feature` flags are dropped when their package isn't selected, since cargo refuses them otherwise), and `.config/nextest.toml` (`quick`: fail fast, failures only).

**Measured** on a 4-core Linux container: `cargo nextest run --release --workspace --features yapocis/rustcpu` builds in 136 s and runs 127 tests in 7 s (one CNN test is 6.8 s). The build needs `CARGO_NET_GIT_FETCH_WITH_CLI=true` behind a proxy, and `gitlab.freedesktop.org` reachable for the patched freetype-sys's FreeType submodule.

**Not verified:** the GPU tiers (no device here).

**Follow-up (same day).** The skill now also lives in an application built on it, the research software's kernel companion and the research software's Python engine; SKILL.md lists all seven repos and adds the kernel companion → Rust engine rule (re-export the bundle, port the CPU kernel, run the Rust engine's tier 0). SKILL.md and affected.py stay identical in all seven.

**CI (same day).** `.github/actions/test-env/action.yml`, a composite action with the cloud environment's setup for a GitHub-hosted runner: the apt packages (cached), Rust with clippy, rustfmt, rust-cache and cargo-nextest, uv and maturin, and `CARGO_PROFILE_*_DEBUG=0`, `CARGO_INCREMENTAL=0`, `COMMONKIT_STORE_MIN_FREE_GB=2`. It lives here because yapocis-rs is public, so every repo's CI can use it. This repo's `build` and `rustcpu` jobs use it in place of their own toolchain and apt steps; their commands are unchanged. `workflow_dispatch` added.

**b3 only (same day).** The maintainer: "No md5 is to be used" and "Drop all MD5 testing. It's legacy." SKILL.md (the same in all seven repos) now says every tier runs b3 only. md5 had been the AI's choice for tier 0/1 when it wrote the skill earlier the same day; the maintainer corrected it. Here: `.test-affected.toml` sets `COMMONKIT_HASH = "b3"`, and CI's `yapocis-rt` step runs once, under b3. `scripts/check-hash-gates.sh` keeps its md5 patterns (they detect hash crates used outside commonkit). Checked by printing tier 0's commands (`COMMONKIT_HASH=b3`) where the diff selects a suite; the CI change runs on this PR.

### 2026-11-12 — The program-cache key goes through commonkit's hash facade (Claude Opus 5.5)

**What the maintainer asked for.** Layer 1 of plum's plan `2026-11-12-commonkit-hash-facade.md` (§3.2), which the maintainer approved with the rest of the coordinated move ("REALLY,REALLY,REALLY try not to use system libraries directly if they are implementations of swappable algorithms. Hashing is a clear one", D19). commonkit 0.2.0 is released; this repository uses it from crates.io.

**What the AI did.**
- `crates/yapocis-rt/src/cache.rs` (~4 LOC changed, ~29 LOC of tests): the compiled-program cache key is `commonkit::digest::Hasher::new()` over the same bytes, so it follows commonkit's switch (`HASH` in the tree's `.policy.json`, then `COMMONKIT_HASH`, then `b3`). Old SHA-256 entries become misses and recompile. Tests: `cache_key_is_the_current_algorithm` (the known MD5 or BLAKE3 of a fixed key; it failed against the SHA-256 key before the change) and `hash_is_what_was_asked` (`commonkit::testing::assert_isolated`).
- `crates/yapocis/src/lib/convolve.rs` and `crates/yapocis/tests/parity.rs` (~5 LOC): the bundle manifest's SHA-256 is `digest::fixed::raw(Fixed::Sha256, …)`, a fixed format digest.
- Manifests: `sha2` is gone; `commonkit = { version = "0.2", default-features = false, features = ["digest"] }` (~8 LOC); both lockfiles refreshed (`bindings/python/Cargo.lock` gains commonkit).
- Gates (~47 LOC): `clippy.toml` bans the hash crates' types (`allow-invalid`), `hash-allowlist.txt` names the two fixed-SHA-256 uses (`convolve.rs`, `scripts/compare-bundle.py`, which gains a comment), and `scripts/check-hash-gates.sh` checks that hash crates appear only under commonkit, that `bindings/python` has exactly one commonkit 0.2, and that no non-test source names an algorithm. CI (~13 LOC) runs `yapocis-rt`'s tests under md5 and then b3 in fresh run folders, and the gate script.

**Checked** (M4 Max, through plum's `hf2_env.py`, an isolated environment): see the PR body for the gate table. A planted `use sha2::Digest;` fails the gate script.

**Division of labor:** the maintainer decided the design; the plum planner wrote the plan; Claude implemented it and wrote this entry.

### 2026-11-11 — `convolve_fast` computes every output, and the bundle from Yapocis3 bf9a0b8 (Claude Opus 5.5)

**What the maintainer asked for.** Yapocis3 #80: the GPU `_fast` convolve kernels returned partial output, and the maintainer chose "Fix it" (plum `docs/QUEUE.md` D7.6). Yapocis3 fixed its templates first (PR #98, merged as `bf9a0b8`); this repository follows, with no downstream pin moves (D7.8). Steps 6–8 approved with CPM (D9.6).

**What the AI did.**
- The bundle re-exported with `yapocis-tools bundle --fixtures` from a fresh scratch venv with Yapocis3 installed from git at `bf9a0b8` (yapocis 1.1.0), not from the maintainer's `.venv`, whose stale metadata said 1.0.0. The diff is exactly the expected one: the `_fast` kernels in the 12 `convolve.*` sources (ocl, metal, cuda × box3, box5, edge3, binomial5), their 12 sha256 entries in `manifest.json`, `yapocis_version` 1.0.0 → 1.1.0, and `SOURCE`. `fixtures/derivation.json` didn't change. `scripts/check-bundle.sh` passes locally.
- `crates/yapocis/src/lib/convolve.rs` (~24 LOC): `convolve_source`'s `_fast` text for OpenCL/rustcpu, Metal and CUDA follows the new templates (work item `g` computes `ret[g*chunk .. g*chunk+chunk-1]` with the main kernel's expression, a `chunk` below 1 counts as 1, no shared buffer, no clamp), so `generated_box3_matches_bundled_text` passes on the new bundle; `convolve_fast`'s doc comment says what it computes.
- `crates/yapocis-rt/src/cpu/kernels/convolve.rs` (~14 LOC): the CPU `convolve_fast` port, which copied the old template's `a[j]` and unwritten outputs on purpose, now computes `convolve` for each of its `chunk` pixels and stops at `width`.
- `crates/yapocis/tests/convolve.rs` (~39 LOC): `fast_variant_matches_the_main_kernel`, on every device that opens: box3 and a 5-tap kernel, `chunk` 64, 1, 7, 0 and `chunk > width`, lengths not a multiple of the chunk, each with `global = ceil(len/chunk)` and `global = len`; `_fast` must equal `convolve` exactly. On rustcpu it failed with the old ports and passes with the new ones.
- No parity fixture was re-recorded: the parity cases skip `_fast`.

**Checked** (M4 Max). `cargo fmt --all --check`; clippy `-D warnings` with `yapocis/ocl,yapocis/metal`, and on `bindings/python`; `cargo test --locked --release --features yapocis/ocl,yapocis/metal`: 130 passed, 0 failed; `cargo test --locked -p yapocis-bundle -p npexact`: 38 passed; `cargo test --locked --release -p yapocis --features rustcpu`: 75 passed. CUDA wasn't run here; Yapocis3's CUDA `_fast` was compiled and tested on the Linux test host's RTX 3080 for #98, and `convolve_source`'s CUDA text has the same tokens as that bundled source.

**Division of labor:** the maintainer decided the fix and approved the steps; the plum planner wrote the plan; Claude re-exported the bundle, ported the text and the CPU kernel, and wrote the test and this entry.

### 2026-11-11 — `xyz2xyY` of a zero sum is (0, 0, Y), and the bundle from Yapocis3 8828079 (Claude Opus 5.5)

**What the maintainer asked for.** Yapocis3 #66: the xyY of black was NaN on the GPU backends and rustcpu, and 0 on numbax. The maintainer chose "Z . With check. Patch. Yapocis first. Accept 0": black gives 0 on every backend, through an explicit `sum != 0` check rather than an epsilon; Yapocis3 first, then this repository; and a zero sum with mixed signs gives 0 too. Yapocis3 merged its half as PR #85 (`8828079`). The maintainer then said "go for 1" for this step.

**What the AI did.**
- `crates/yapocis-rt/src/cpu/kernels/colormath.rs` (~8 LOC): the CPU port of `xyz2xyY` returns `(0, 0, Y)` when `x + y + z == 0`, the OpenCL text's `sum != 0.0f ? x/sum : 0.0f`. Before, it gave NaN for black and ±inf for (0.5, −0.5, 0). `xyY2xyz` already returned (0, 0, 0) at y == 0 and isn't changed.
- The bundle re-exported with `yapocis-tools bundle --fixtures` from Yapocis3 `8828079`. Nothing changed but #66's: the `xyz2xyY` lines in `ocl/colormath.cl`, `metal/colormath.metal` and `cuda/colormath.cu`, their three sha256 entries in `manifest.json`, and `SOURCE`. The only kernel-template commit in Yapocis3 between `7e98bb0` and `8828079` is `575c0a5` (#66), and `fixtures/derivation.json` came out byte-identical. `scripts/check-bundle.sh` against `8828079`: "bundle is up to date".
- `crates/yapocis/tests/libs.rs` (~67 LOC), on every backend that opens: `xyz2xyy_of_a_zero_sum_is_zero` (+0 and −0 black and (0.5, −0.5, 0) give (+0, +0, Y) bit for bit; an ordinary pixel still divides) and `xyy2xyz_with_zero_y_is_zero` (y = ±0 gives (0, 0, 0)). The first failed before the change on rustcpu, OpenCL and Metal (NaN, NaN; inf, −inf). The second passed before and after: it guards behaviour that was already right.
- No parity fixture was re-recorded. Every recorded `colormath.xyz2xyY` input (M4 OpenCL and Metal, RTX 3080 OpenCL and CUDA, PoCL CPU) was checked: none has a zero sum, so none of their outputs can change.
- Cross-check, outside this repository: Yapocis3's numbax `xyz2xyY` (jit) agrees bit for bit with an f32 emulation of this port on 1.5 million uniform, log-scaled and signed pixels and on the zero sums.

**Checked** (M4 Max). `cargo fmt --all --check`; clippy `-D warnings` with `yapocis/ocl,yapocis/metal`; `cargo test --release --features yapocis/ocl,yapocis/metal`: 129 passed, 0 failed; `cargo test -p yapocis-bundle -p npexact`: 38 passed; `cargo test --release -p yapocis --features rustcpu`: 74 passed. `YAPOCIS_PARITY_EXACT=1`: 127 passed, and the two known last-bit failures (`custom_weights_match_cpu_and_bundled_variant` and `fft_analysis_matches_python`'s coherence, both on Metal), with the same values on `main`. All with `--locked`; `Cargo.lock` didn't move. **Not run:** CUDA and NVIDIA OpenCL on the Linux test host, skipped at the maintainer's direction ("CP, skip the [Linux test host] tests"), and PoCL.

**Ruled out.** The first GPU test run failed `npexact`'s `complex_multiply_matches_numpy` with "No such file or directory". Its release test binary was stale, built on 2026-11-07 from another clone that shared this `target/`, so its `CARGO_MANIFEST_DIR` pointed at a scratch directory that no longer exists, and cargo didn't rebuild it. `cargo clean --release -p npexact` fixed it. That was a problem with the build setup, not with this change.

### 2026-11-11 — CI's apt step can no longer hang for 25 minutes (Claude Opus 5.5)

**What the maintainer asked for:** "Why does CI for yapocis-rs take so long?", then "2 and 3": merge PR #20 past its failed build job, and fix the workflow in its own PR.

**Cause (AI, from the run log):** PR #20's `build` job failed after 26 minutes, and its re-run hung on the same step: the hosted runner could not resolve `security.ubuntu.com`, and `apt-get install ocl-icd-opencl-dev` retried for about 20 minutes before failing with exit 100. Cargo never ran. Runs on main normally take 1 to 3 minutes.

**Change:** `.github/workflows/ci.yml` (~7 LOC): the install step has a 5-minute `timeout-minutes`, and apt runs with 3 retries and 20-second HTTP timeouts. This bounds the wait; it does not make the job pass during a mirror outage, which still needs a re-run.

### 2026-11-11 — CUDA's open is an error, not a panic, where there is no NVIDIA driver (Claude Opus 5.5)

**What the maintainer asked for.** Bug B7 of an application built on it: "deploy on Cuda by preferences over OpenCL". That application now tries CUDA first off the Mac, so a Linux machine with no NVIDIA driver must fall back to OpenCL, not lose its engine.

**The defect.** cudarc (`dynamic-loading`) loads libcuda and NVRTC on first use and panics when either isn't there, so `CudaDevice::open` panicked instead of returning an error; `Device::default` with the `cuda` feature panicked on such a machine before reaching OpenCL. AI-written code (the CUDA backend) that assumed a driver.

**What the AI did** (~10 LOC, ~12 of test): `CudaDevice::open` checks cudarc's `is_culib_present` for the driver and for NVRTC first and returns `Error::Backend` naming the missing library. A unit test opens CUDA under `catch_unwind` and requires no panic (fails before the change on a Mac built with `cuda`).

**Checked.** Mac: fmt; clippy `-D warnings` with `yapocis/ocl,yapocis/metal,yapocis/cuda`; the new test with `-p yapocis-rt --features cuda` (no driver: an error). The Linux test host: the same test with the driver present (opens). The full release suites weren't rerun: the change is in `cuda.rs` alone, which the Mac's ocl/metal gate doesn't compile.

### 2026-11-09 — A software renderer (Windows' WARP) is no longer taken for a GPU (Claude Opus 5.5)

**What the maintainer asked for.** While the research software's desktop app was being brought up on a Windows 11 ARM64 VM, the maintainer asked whether it was now "finding an OpenCL engine, and if so, if it's slower", then said "Yes" to fixing the choice here, on a branch, and testing it there.

**What happened.** The VM has no GPU driver. Microsoft's OpenCL, OpenGL and Vulkan Compatibility Pack (installed for the app's OpenGL window) exposes Windows' software rasterizer as an OpenCL device named "Microsoft Basic Render Driver" (WARP, via OpenCLOn12). `Device::default` takes the first backend that opens, and OpenCL comes before rustcpu, so it chose WARP. A Pen and Ink #1 render that rustcpu did in 35.7 s had not finished on WARP after about 8 minutes at 100% of 4 vCPUs; the app's window starved meanwhile.

**What the AI did** (~85 LOC of code, ~110 of tests):
- `RawDevice::is_software_renderer` (default false); the OpenCL device answers by name. The list of names is one constant in `device.rs`, holding WARP's.
- `Device::default` takes candidates through `first_hardware`: the first device that opens and isn't a software renderer wins; a software one is kept only as a last resort, so a build without rustcpu still renders (slowly) rather than finding nothing. Candidates are opened lazily, so nothing after the chosen device is opened. `YAPOCIS_BACKEND` and `YAPOCIS_DEVICE` still choose exactly what they name, WARP included.
- Within OpenCL, the preference order (ocl/device.py's) is now `preferred_device`, a pure function, and WARP is never one of its picks while another device exists. OpenCLOn12 on a machine that does have a GPU (a Snapdragon laptop, say) can list WARP beside the GPU's adapter, and the old "first non-CPU device" rule could have taken WARP there. Otherwise the order is unchanged, including "else the last device".
- 10 unit tests: the name match; `first_hardware` (hardware after software wins, software when nothing else opens, the last error when nothing opens, laziness); and `preferred_device` (vendor GPU first, an unnamed GPU over WARP listed first, a CPU device over WARP, WARP alone left to the last-device rule, the old last-device rule otherwise).

**Checked.**
- Mac: `cargo fmt`; clippy clean with `-D warnings` as CLAUDE.md gives it (`--features yapocis/ocl,yapocis/metal`) and for `yapocis-rt` with `ocl,rustcpu,metal`; `cargo test --release -p yapocis-rt --lib --features ocl,rustcpu,metal`: 13 passed (the 10 new ones among them).
- ARM64 VM, compatibility pack installed, no `YAPOCIS_BACKEND`: the research software's desktop app built against this branch (all five yapocis-rs crates patched to a local copy) chose `rustcpu: cpu` and rendered Pen and Ink #1 in 4.9 s.
- Not checked: a machine with both a real GPU and WARP in its OpenCL list (covered only by the unit test), and the full GPU/parity suites, which this doesn't touch.

**Ruled out.** `cargo clippy -p yapocis-rt --all-targets` with no backend feature fails with 4 errors (unreachable statement, unused `mut` and `selector`, `select` unused). They are the same on `main` before this change; that configuration isn't one CLAUDE.md builds.

### 2026-11-08 — Python bindings: embeddable, and NumPy arrays used in place (Claude Opus 5.5)

The maintainer asked to "Bring [the research software] forward to new crates", chose "Add the rustcpu engine", and then chose a wheel built from the research software's Rust engine that carries its kernel companion's ports too. Later: "Fix the GPU bugs, too".

**What the AI did** (~130 LOC changed):
- **Embeddable bindings.** `bindings/python` (`yapocis-py`) is also an rlib, with `add_to_module`. Its own module entry point is behind a default-on `module` feature. An extension module that also registers its own CPU ports can therefore build on it: the research software's Rust engine's `bindings/python` does, for its kernel companion. The two must share one yapocis-rt, so both come from the same yapocis-rs revision.
- **NumPy arrays used in place.** The bindings now treat a NumPy array as its own device buffer, as numbax does and as a GPU's buffer bound to the array does. Each array is wrapped in place, writable, through the new public `BufferAny::wrap_host`, whatever the parameter's role, so a kernel's write to an `in` parameter persists. An array passed twice is one buffer; read-only arrays are never written; an array the backend can't use in place is copied in and back.
- **Why:** the kernel companion's `label` interface declares `first`'s output as `in`, and the research software relies on the kernel's write to it persisting, as it does on a GPU and on numbax. Before this change, its two label tests produced empty pictures on rustcpu.
- **README:** how to embed the bindings.

**Verified (M4 MacBook):**
- **yapocis-rs:** workspace tests (OpenCL, Metal, rustcpu) without npexact, 90 passed; `-p npexact`, 28 passed.
  - In a combined run the five npexact fixture tests failed. Their test binaries had been built from another session's scratch copy of yapocis-rs (`/private/tmp/.../rsmerge/yapocis-rs`), which shares this target directory, and they looked for fixtures under that copy's path. Built here, they pass.
- **Yapocis3** with the rebuilt wheel, `tests/lib` and `tests/backend` on rustcpu: 442 passed, 44 skipped, 0 failed.
- **The research software's Python engine** on the Rust engine's wheel built from this: 699 passed, 0 failed (3 failed before).
- Clippy is clean, including the bindings with and without `module`.



The maintainer asked for a rustcpu performance test on the Linux test host, then: "do all three fixes and rerun the affected code on [the Linux test host]". The fixes were the three this ledger's previous entry and `claude-debug/PERF_RUSTCPU_LINUX_HOST.md` proposed.

**What the AI did** (yapocis-rt, ~350 LOC changed):
- **Argument views:** `cpu/args.rs`'s `Input` and `Output` hold the typed slice they serve, computed once, and the buffer's lock guard. Before, every element access re-checked a byte-to-element cast. The operator and graphics ports take generic closures instead of `fn` pointers.
- **No host copies:** `RawDevice` gains `runs_on_host()` and `wrap_host()`, both off by default, so every GPU backend is unchanged.
  - **On the CPU:** for synchronous calls, `Program::call` runs kernels on the caller's arrays in place, and writes each `out_like` result straight into the array it returns.
  - **The buffer:** `CpuBuffer` became a lock plus a byte pointer: its own aligned storage, or the caller's for one call. The two `unsafe` operations (forming the byte slice under the lock, and `wrap_host` itself) are confined to it, with their safety conditions written down.
  - **`in` arrays:** wrapped read-only; a kernel that writes an `in` parameter gets a private copy that is discarded, as on a GPU.
  - **Fallback:** an array that isn't 8-byte aligned is copied as before.
- **Parallel histogram:** partial histograms per 16K-element chunk, built in parallel by the new `par::map_each`, are added in chunk order. The integer counts are exact.
- **Test change:** `yapocis-rt`'s buffer-cache test now expects the CPU backend not to use the cache.

**Measured** (`claude-debug/PERF_RUSTCPU_LINUX_HOST.md`):
- **rustcpu itself, on the Linux test host:** 1.86× faster on 80 threads and 1.32× faster on one thread (geometric means).
- **Against numbax, on the Linux test host:** from 1.38× to 2.57× on all threads, and from 0.56× to 0.74× on one.
- **Largest gains:** the histogram (11.5×), gradient (2.9× on 80 threads), add (5.8× on one thread).
- **M4 Max, one thread:** `operators.add` went from 2.44 ms to 0.52 ms.
- **Unchanged:** the compute-bound kernels (gaussian, median3x3, simplex).

**Verified (M4 MacBook):**
- `cargo test --release -p yapocis --features rustcpu`: 72 passed.
- The workspace on OpenCL, Metal and rustcpu: all passed, after the buffer-cache test was adjusted.
- The research software's kernel companion, in its Rust engine, against this runtime: 47 passed.
- Clippy is clean, including the bindings.

**Defects and corrections:**
- **A deadlock in the first `CpuBuffer::read`:** it blocked on its lock. Where an output was taken before an aliased input, that would have deadlocked instead of panicking with "take inputs before outputs". I noticed it reviewing my own change before it ran, and replaced it with `try_read`.
- **The buffer-cache test failed** on the CPU backend, because the CPU backend no longer allocates device buffers. That was the intended effect of fix 2; the test was adjusted to assert it.

**Merged:** PR #17, as `570655a`, after CI passed: build, bundle-drift and `rustcpu` on Linux x86-64. The research software's Rust engine was then repinned to it (its PR #48). The working worktree was removed. Its untracked `claude-debug` material (the benchmark scripts and Rust benchmark crate, the raw M4 and Linux test host results, the report PDFs) was first moved into the main checkout's `claude-debug/` and checked byte for byte. The Linux test host's benchmark worktree (`~/workspace/yapocis-rs-perf`) was removed too; its results had already been copied here.

### 2026-11-08 — The `rustcpu` backend: every kernel in plain Rust on the CPU, and Python bindings for Yapocis3 (Claude Opus 5.5)

The maintainer: "Start a worktree to provide a CPU only version of all kernels. Emphasize simplicity and readability of the generated code. The object is to provide a fallback for systems … that do not have any GPU (even a software OpenCL) implementation … Attempt parallelism only if it is easy to reason about." Later: "go ahead with rustcpu" (a Yapocis3 backend through Python bindings), and "backend name should be the same -- lets go with rustcpu for both."

**The backend (`yapocis-rt`, feature `rustcpu`, `Backend::RustCpu`).** It implements the existing `RawDevice` interface, so argument derivation, dispatch sizes, the buffer cache and every library port are shared with the GPU backends. Buffers are host memory. "Compiling" an interface looks up its Rust ports, and a launch calls the port with the arguments in the OpenCL kernel's order. The ports follow the bundle's OpenCL text, quirks included: boundary tests, integer types, and `double` literals computed in `f64`. The numbax kernels were only an outline, because they pad and guard differently. The convolution families read their weights back out of the OpenCL source, so weights generated at runtime work too. Parallelism (rayon) is used only where each work item writes just its own outputs, through two helpers (`par::map`, `par::map_chunks`). Histograms, atomics and scatter writes run sequentially. A registry (`cpu::kernels::register`) lets a crate with its own bundle add ports; the research software's Rust engine uses it for its kernel companion.

- `crates/yapocis-rt/src/cpu/`: the device, argument views and parallel helpers (~420 LOC), and 174 kernel symbols ported in `kernels/` (~3,000 LOC). One coordinating session wrote the plumbing and the convolution, operator and mandelbrot ports; five parallel sub-agents ported the other families.
- `Backend::source_backend()`: the CPU backend loads the OpenCL source and launches like OpenCL. `BufferAny::alloc`, `upload_bytes` and `download_bytes` are now public, for the bindings.
- Tests: the parity replay runs on the CPU against PoCL's CPU OpenCL fixtures (`ocl/cpu`, or `YAPOCIS_CPU_REFERENCE`). `tests/cpu_{filters,pixels,cnn,signal}.rs` compare the CPU with OpenCL and Metal for kernels the fixtures don't cover, and skip without a GPU (~750 LOC). CI gains a `rustcpu` job running the whole test suite on the CPU backend, the first kernel parity CI can run.
- `bindings/python` (~320 LOC): the PyO3 module `yapocis_rs`, outside the workspace, used by Yapocis3's new `rustcpu` backend (Yapocis3 branch `rustcpu-backend`, uncommitted there). Yapocis3's suite on numbax plus rustcpu: 958 passed, 33 skipped, 0 failed.
- README and CLAUDE.md sections. This commit also carries the earlier README update (the npzfile crate, complex64 multiply, Metal on iOS, and the quantile variants).

**Verified:** on the M4 MacBook, `cargo test --release --workspace` with OpenCL, Metal and rustcpu: 118 passed. `-p yapocis --features rustcpu` alone: 72 passed. Clippy (`-D warnings`) is clean, including the bindings. Not run: CUDA hosts (no change to that path), and Linux CI (it runs when this is pushed).

**Merged:** PR #16, as `abdd32b`, after CI passed: build, bundle-drift, and the new `rustcpu` job, which ran the whole yapocis test suite on the CPU backend on Linux x86-64. The Yapocis3 side of the bindings merged there as PR #77 (`9d4ec87`), and the research software's Rust engine's ports as PR #48 (`3bdcc2a`).

**Defects and corrections, and how they were caught:**
- **Missed source lookups:** the first wiring took kernel sources by the backend's own name in `lib::convolve` and `lib::graphics`, so the CPU backend reported "backend unavailable". The test suite caught it.
- **Hidden dependency:** `cpu/args.rs` used a bytemuck function that compiles only when another crate enables its `extern_crate_alloc` feature. A sub-agent's `cargo clippy -p yapocis-rt` caught it.
- **Bad backend design (maintainer):** I first proposed that Yapocis3 select the Rust runtime's backend through `YAPOCIS_DEVICE`. The maintainer asked whether `YAPOCIS_BACKEND=rust YAPOCIS_DEVICE=cuda` would then do something. It would have, which showed that I was overloading a device selector. The design became a single CPU-only `rustcpu` backend.
- **Two names (maintainer):** I named the Rust backend `cpu` while the Python one was `rustcpu`. The maintainer made it one name.
- **Upgraded NumPy:** installing the wheel into Yapocis3's venv upgraded its NumPy from 2.3.3 to 2.5.4. I caught it from the install output and restored 2.3.3; installs now use `--no-deps`.
- **Still present:** the per-element cost of `Input`/`Output` views. A benchmark against numbax (`claude-debug/PERF_NUMBAX_VS_CPU.md`) found that their `Deref` re-checks a byte-to-element cast on every access, which makes small memory-bound kernels 3 to 23× slower than numbax on one thread. A temporary experiment cut `add` from 2.24 ms to 0.49 ms, but no fix is applied.

**Found and recorded, not fixed here (upstream or fixtures):**
- **Stale fixture:** PoCL's `ocl/cpu` Mandelbrot fixture predates the first-escape change. It is skipped on the CPU by file hash until it is re-recorded on the Windows VM (the maintainer's call).
- **Yapocis3 bundle quirks the ports reproduce:**
  - vgg16 `matrix_multiply_simd` indexes its output in 1-D on Metal but 2-D in OpenCL.
  - vgg16 `batch_norm` computes only part of its output, because `depth_of` means one dimension in dispatch and another in argument derivation.
  - `zcs` reads its neighbours at channel 0 for every channel.
  - The 3-D simplex fixtures differ by about 0.49 between OpenCL and Metal/CUDA.
- **Reports:** `claude-debug/PERF_NUMBAX_VS_CPU.md` (the CPU backend is 2.8× faster than numbax on all cores, geometric mean, and 0.82× on one thread) and `claude-debug/MISSING_INTERFACES.md` (the 26 project interfaces in no yapocis-rs bundle).

### 2026-11-07 — CUDA simplex from Yapocis3 7e98bb0; the RTX 3080's re-recorded fixtures (Claude Opus 5.5)

- **The kernel:** `bundle/cuda/simplex.cu` is regenerated from Yapocis3 `7e98bb0` (its #76). CUDA's `simplex2d` now takes its coordinates as OpenCL and Metal do; before, its field was theirs transposed (the maintainer: "Make cuda noise match").
- **The fixtures, recorded on the Linux test host's RTX 3080:**
  - the CUDA library fixture `simplex.all`;
  - the CUDA and OpenCL Mandelbrot fixtures, left over from the first-escape change (they were on the Linux test host's clone, uncommitted).

**Verified:** `cargo test --release` on the Linux test host (CUDA, OpenCL: 109 passed) and on the M4 MacBook (Metal, OpenCL: 109 passed).

**Still to do:** the Windows VM's CPU OpenCL Mandelbrot fixture still needs re-recording there.

### 2026-11-07 — Metal on iOS (experimental branch `ios-metal`) (Claude Opus 5.5)

The maintainer: "evaluate moving [an application built on it] to native Mac and iOS on swift", then "Try integrating into [the research software's app] as a local alternative", and on hearing it was Mac-only: "Macos only is useless, almost. Why not iOS?".

`yapocis-rt` built its Metal backend only for `target_os = "macos"`. Four cfgs (`lib.rs`, `device.rs`, `Cargo.toml`) now also take `ios`; `metal.rs` needed no change, because `MTLCopyAllDevices` exists on iOS 18. A research agent found and tried the change on a scratch copy.

**Verified:** the research software's app's renderer renders through it on the iPhone simulator's GPU (`metal: Apple iOS simulator GPU`), and on the Mac. A build was installed on the maintainer's iPad Pro (M4) and launched.

**Not run:** this repo's own test suite for iOS targets (no iOS CI); a render on the iPad itself, which is still to be tried.

**Merged into `main` (2026-11-07).** The maintainer asked for it, so that the research software's Rust engine and an application built on it can pin it from GitHub rather than a sibling checkout. Before merging, `cargo test --release --features yapocis/ocl,yapocis/metal` passed on the M4 MacBook (109 passed) and clippy was clean. Not rerun on the Linux test host: the change only adds `ios` to Metal's cfgs.

### 2026-11-07 — `npexact::order::quantile_linear_f32_f64q` (Claude Opus 5.5)

Moving the research software's Rust engine from yapocis-rs `1fbf919` to `783f2da` moved 26 of the 157 exactness digests of an application built on it, all of them style renders. The cause was 0.1.1's `quantile_linear_f32` (the PlumCraft ports, 49e357d). It now computes the virtual index and gamma in float32, as NumPy 2 does for a Python-float `q`. The research software's digests were recorded with the float64 index the function used before.

- **The fix:** both behaviours are kept. `quantile_linear_f32` stays NumPy 2's, which PlumCraft relies on through crates.io. The new `quantile_linear_f32_f64q` is the earlier float64 one, which the research software's Rust engine now calls.
- **The test:** on 39,402 cases it equals the float64 formula bit for bit, and it shows that the two functions do differ.
- **Confirmed:** with the old body restored locally, that application's gate passed all 157 workflows, each engine starting on an empty checkpoint store.
- **How the change slipped through:** the AI's first run against the local checkouts reported 156 of 157. The renderer's checkpoint cache is keyed by a fixed code version, so it served stages computed by the old code. The gate now gives each engine an empty store.
- **Not published:** this exists only on the git branch, not as a crates.io release. ~60 LOC.

### 2026-11-06 — `npzfile` (zip 9); Histogram and Mandelbrot kernels from Yapocis3 29f8403 (Claude Opus 5.5)

**The zip advisories.** The maintainer asked to "look at the dependabot alerts" on an application built on it, then to "get started on the zip fix". All four alerts (one critical, two high, one moderate) were against `zip` 6.0.0. It reached that application only through `ndarray-npy` 0.10's `npz` feature, enabled here and in the research software's Rust engine, and 0.10 is the newest `ndarray-npy`. The new crate `crates/npzfile` (~190 LOC with its test, `publish = false`) is `ndarray-npy`'s `NpzReader` and `NpzWriter` API on `zip` 9.4 (deflate only), reusing `ndarray-npy`'s `.npy` reading and writing. `yapocis::lib::cnn`, and the tests of `yapocis` and `npexact`, use it. The workspace's `ndarray-npy` no longer turns on `npz`. `Cargo.lock` holds only `zip` 9.4.1. `npexact` itself gained no dependency, since PlumCraft takes it from crates.io.

**The kernels.** These were regenerated from Yapocis3 `29f8403` (`bundle/SOURCE`), whose AI.md has the details. They follow the maintainer's rulings on the comparison of the array kernels with the research software's: the histogram bins now span `low..high`, and Mandelbrot stops at the first escape. The Metal and OpenCL Mandelbrot parity fixtures were re-recorded on the M4 MacBook. New test `histogram_bins_span_low_to_high`.

**Verified:** `cargo test --release --features yapocis/ocl,yapocis/metal` and clippy (`-D warnings`) on the M4 MacBook.

**Not verified:** CUDA. The Linux test host's Mandelbrot fixtures (CUDA and OpenCL on the RTX 3080) and the Windows VM's CPU OpenCL fixtures are from the old kernels, so the Mandelbrot parity cases will fail there until they're re-recorded on those machines.

**Defect in AI-written code:** the first version of the new test failed clippy's `manual_repeat_n`, caught by clippy before the commit.

### 2026-11-05 — `npexact` 0.1.2 published (Claude Opus 5.5)

The maintainer: "release npexact 0.1.2". It is an addition, `npexact::complex` (#11), so a patch version, as the maintainer named it. `yapocis` depends on 0.1.2, and the crate description now mentions the complex64 multiply. Before uploading, `cargo test -p npexact --release` passed (27 tests) and `cargo publish --dry-run` built the crate from its packaged form. Tagged `npexact-v0.1.2`, the first tag for an npexact release (0.1.1 had none). PlumCraft can then call `Mul::array_default()` instead of its own copy.

### 2026-11-05 — `npexact::complex`: numpy's complex64 multiply, fused where numpy's loop fuses (Claude Opus 5.5)

**What the maintainer asked:** they put `fix approved` on #10 and said "fix approved bugs". #10 was filed from PlumCraft, whose Mandelbrot kernel borrowed `random::Contraction::host_default()` for a complex multiply and so got x86-64 wrong.

**What the AI did:** it measured first, then ported.

- **The measurement:** a probe (PlumCraft's `claude-debug/complex64_mul_model_probe.py`, numpy 2.3.3 on both machines) matched numpy's products against five candidate models.
  - **Arrays:** on the M4 Max and on the Linux test host's Xeon (FMA3, AVX2), every product of a contiguous array of every length, a strided view and an array times a scalar is `re = fma(ar, br, -[ai*bi])`, `im = fma(ar, bi, [ai*br])`, the bracketed product rounded first.
  - **Scalars:** numpy scalars go through compiled C and are fused on the Mac but plain on the Xeon. So the issue's ask, a runtime rule, was half the answer.
- **`src/complex.rs` (~138 lines):** `Mul { Plain, Fused }`.
  - `array_default()` decides at run time: fused on aarch64, and on x86-64 when `is_x86_feature_detected!` finds `fma` and `avx2`.
  - `scalar_default()` decides at build time, as the other policies do.
  - `array_for(machine, fma3_and_avx2)` and `scalar_for(machine)` serve replay, and `mul_c64` and `multiply_c64` are the arithmetic.
  - The crate docs name `Mul` as the one policy that asks the CPU.
- **Fixtures:** a new `complex` case for both hosts, recorded with Yapocis3's new section (branch `complex64-fixtures`). Only `complex.npz` and its index entry were added, since everything else was kept as committed.
- **`tests/complex.rs` (~163 lines):** it replays both hosts anywhere, under each host's rules. That's 52,651 products per host, bit for bit with any NaN matching any NaN, specials included. It also asserts that the other rule misses numpy on each host, so the fixtures really tell the rules apart.
- **Checked:** npexact's whole suite passes, clippy is clean on arm64 and for `x86_64-apple-darwin`, and fmt passes.

**Not covered, and said so in the docs:** x86-64 without AVX2 (assumed plain), and AVX-512 hosts (assumed fused). The issue's second ask, to check which other ported loops depend on numpy's runtime dispatch, wasn't done. `MinMax` and `Quadrant` are still decided at build time, which the two hosts' fixtures prove for those two CPUs only.

**Defect in AI-written work:** the first unit test meant to show the rules differ used (1+ε)² − (1−ε)², which is 4ε under both. It was caught before commit by working the arithmetic, and replaced with a deterministic search.

### 2026-11-03 — `npexact` 0.1.1 published (Claude Opus 5.5)

The maintainer: "Publish npexact". The AI gave npexact its own version, 0.1.1, instead of the workspace's 0.1.0, because the changes since the last release are additions plus two bug fixes. `yapocis` depends on the new version, and the crate description now mentions elementwise ops. Before uploading, `cargo test -p npexact --release` passed (24 tests) and a dry run built the crate from its packaged form.

### 2026-11-03 — `npexact`: PlumCraft's hand-ported numpy behaviours, and x86-64 fixtures (Claude Opus 5.5)

The maintainer asked first to "assess the gap between npexact and all of numpy", then: "Move the hand-ported behaviours into npexact, record fixtures on Linux and test."

**What the AI did.** It moved the numpy behaviours that PlumCraft's array engine had written itself into npexact. Each one is held to fixtures numpy recorded through yapocis3's `host_fixtures.py`.

- `elementwise.rs` (new, ~215 LOC): `maximum`, `minimum`, `clip_min`, `sign`, `mod` and `nan_to_num`.
- `extrema.rs` (new, ~230 LOC): `max`, `min`, `nanmax`, `nanmin` and int64 `cumsum`.
- `fft.rs` (new, ~50 LOC): `fftshift_2d` and `ifftshift_2d`.
- `order.rs` (+185/−9): `sort_f32`, `searchsorted`, `lexsort_f32`, `nanpercentile_linear_f32` and `unique_inverse_i64`.
- `hist.rs` (+9): `linspace_f64_as_f32`.
- `simd_math.rs` (+63/−6): `Quadrant`.
- `tests/ops.rs` (new, ~330 LOC): replays every host's fixtures under that host's policies.

It also recorded a full fixture set on the Linux test host (Xeon E5-2698 v4, AVX2, no AVX-512; numpy 2.3.3, as on the Mac), which adds 31 MB.

**Defects in earlier AI-written npexact code, caught by the new fixtures:**

- `quantile_linear_f32` was 1 ulp off on both hosts, for example at `q = 0.9` with 2 or 5 values. With a Python-float `q`, NumPy 2 does the virtual index, gamma and the interpolation in float32, but npexact did them in float64. It now works in float32 throughout.
- `sin_f32`/`cos_f32` were 1 ulp off in 470 of 355,342 lanes on x86-64. GCC, which builds numpy's Linux wheels, fuses `x * 2/π + magic` into one FMA; clang on macOS doesn't. The fix is `Quadrant::{Separate, Fused}`, defaulting by architecture, and each model matches every lane on its host. The AI found this with Python lane models (`claude-debug/npexact/sincos_x86_*.py` in PlumCraft).
- `tests/simd_math.rs` assumed numpy's float32 `exp`/`log` are libm calls. That holds only on arm64, so the expectation now follows the architecture.

**A difference between the CPUs, not a bug.** numpy's `maximum`/`minimum` follow IEEE on arm64 (`+0` beats `-0`), while on x86-64 `maxps` gives a tie to the second operand. That makes x86's `max`/`min`/`nanmax`/`nanmin` of an array depend on numpy's AVX2 reduction order. The AI modelled that order in Python (`avx2_reduce_sim.py`), then ported it from `loops_minmax.dispatch.c.src` into `MinMax::X86`. All 2,054 `extrema` checks match on both hosts.

**Not reproduced:** where `np.sort` puts `-0` and `+0` depends on its sort library (Highway or x86-simd-sort). This is documented, and the test ignores zero signs. AVX-512 loops are unproven.

**Tests.** `cargo test -p npexact --release` passes on the Mac and on the Linux test host. Both hosts' fixtures for the new sections replay on either machine. Workspace clippy (`ocl`, `metal`, `-D warnings`), fmt and `cargo doc` are clean. Not yet published: the crate's version still comes from the workspace (0.1.0).

### 2026-11-02 — `npexact` ready for crates.io (Claude Opus 5.5)

The maintainer: "Publish npexact". PlumCraft's array engine depends on it, and crates.io refuses git dependencies. The AI removed `publish = false`, added the licence to the crate, and excluded `fixtures` (22 MB, over the 10 MB limit) and the tests that replay them, which stay in this repository. All 16 of the crate's tests passed here first, and a dry run built the crate from its packaged form.

### 2026-10-30 — `extent_freetype`, and fixtures re-recorded on Apple OpenCL and the RTX 3080 (Claude Opus 5.5)

The maintainer: "port extent_freetype; restart the python fleet; update the fixtures, you can use [the Linux test host] for the 3080."

**What the AI did.**

- `typeset::extent_freetype`, sharing its box calculation with `render_freetype`. `typeset.rs` +33/−10.
- Fixtures re-recorded for Metal and OpenCL on the M4 Max, and for CUDA and OpenCL on the RTX 3080 on the Linux test host, in a temporary directory there, with the render workers left running.
- Extents replayed in `tests/graphics.rs` (+12), and `spec_batch` compared numerically on every backend but PoCL (`tests/processing.rs` +4/−4).

**What the re-recording showed.** Existing fixtures held up: on the RTX 3080's CUDA set, everything but the index matched. RTX OpenCL's truetrace set was stale from the initial import, and Apple OpenCL's `spec_batch` predated the race fix. The HSI plane kernels `rgb2hsi` and `hsi2rgb` now have real fixtures on all four devices, which they never had; the generator was fixed in Yapocis3 #71.

**Tests.** With `yapocis/metal,yapocis/ocl` on the M4 Max: 95 passed, 0 failed. With `yapocis/ocl,yapocis/cuda` on the RTX 3080: 95 passed, 0 failed, with 97 kernel cases matched on each backend, checked so the run couldn't pass by looping over no devices. Clippy and `cargo fmt --check` clean on the M4 Max.

**Not done.** The PoCL fixtures (`ocl/cpu`) are from the Windows VM and weren't re-recorded. `coherence` and `custom_weights_match_cpu_and_bundled_variant` still fail under `YAPOCIS_PARITY_EXACT=1`.

### 2026-10-30 — `svg_regions` no longer reproduces the outer-ring bug (Claude Opus 5.5)

The maintainer: "fix the svg bug". Yapocis3's `write_svg_regions` wrote outer rings as polygons with `curve="cubic"`, and the port reproduced that deliberately. Both are fixed together, and `truetrace.regions.svg` is regenerated for all five device folders; it comes from CPU code, so it's one file. The RTX 3080 OpenCL copy had been stale since the initial import, predating the nesting fix, unnoticed because that test reads only the first backend a host offers.

`truetrace.rs` +7/−12. With `yapocis/metal,yapocis/ocl`: 95 passed, 0 failed; clippy clean.

### 2026-10-30 — Bundle from Yapocis3 `ea57832`, Metal fixtures re-recorded, `trace_regions` and `regions_svg` (Claude Opus 5.5)

The maintainer asked "What is missing for parity between yapocis-rs and yapocis3?", then "Go for 1-3" from the answer's list.

**What the AI did.**

- **Bundle.** Only `metal/truetrace.metal` changed (Yapocis3 `7d25604`, the lambda became an inline function), with its hash and `SOURCE`. A fresh export shows no drift.
- **Metal fixtures.** Re-recorded on the M4 MacBook. Every kernel fixture and all but one library data fixture came out unchanged. New: `regions_svg` text fixtures and `models.resnet50` and `models.vgg16`.
- **Port.** `trace_regions` is split out of `trace_mask`, and `regions_svg` writes the outlines as SVG, ported byte for byte. `truetrace.rs` +105/−9, `tests/processing.rs` +43/−5, kernel +11/−5.

**A gap closed.** `spec_batch` in `fft.analysis` was the one data fixture that changed: up to 36.8 on 0.82% of elements. The test only checked its shape, because the batch path used to vary between runs. Forty runs in Python were now identical on Metal and on OpenCL, and Rust matches the new fixture, so the Metal check is numeric. The old fixture most likely came from before the butterfly race fix; that's an inference, not something reproduced.

**Defects.** Writing the port through a shell heredoc stripped its string escapes. The compiler caught that before any test ran. `svg_regions` still reproduces `write_svg_regions`' outer-ring bug on purpose.

**Tests.** With `yapocis/metal,yapocis/ocl`: 95 passed, 0 failed; clippy and `cargo fmt --check` clean. The local-engine tests of an application built on it, exact suite included, pass against this tree. `YAPOCIS_PARITY_EXACT=1` fails `coherence` and `custom_weights_match_cpu_and_bundled_variant` with last-bit differences, identically on `543e0c4` without this work, so those failures aren't from here and aren't fixed.

**Not done.** The OpenCL and CUDA fixtures are still from `2909778`, without `regions_svg` cases and with the shape-only FFT check.

### 2026-10-26 — Parity fixtures for CPU OpenCL (PoCL 7.2), recorded on the Windows VM (Claude Opus 5.5)

**What the maintainer asked for.** Eight tests failed on the Windows VM because no fixtures existed for its only OpenCL device, PoCL on the CPU. The maintainer: "You may be able to record PoCL fixtures on [the Linux test host]", then "Go ahead and record the fixtures after the build".

**Where they were recorded, and why not on the Linux host.** The Linux host's PoCLs are 1.8 (LLVM 11, the system ICD) and 3.0-rc2 (LLVM 14, PyPI's `pocl-binary-distribution`), and both name the device `pthread-Intel(R) Xeon(R) …`. The VM's is PoCL 7.2 (LLVM 22) named `cpu`. The tests look fixtures up by device slug, and a compiler eleven major versions older need not reproduce PoCL 7.2's results, so the fixtures were recorded on the VM with the yapocis3 commit `SOURCE` names: `yapocis-tools bundle --parity ocl --parity-lib ocl`.

**What the AI did.** `bundle/parity/ocl/cpu/` (95 kernel cases) and `bundle/parity/lib/ocl/cpu/` (67 library cases), 166 files, 3.1 MB; a `parity (cpu)` line in `SOURCE`. Skipped by the recorder: the HSI pair (not reproducible) and the two CNN models (no weights on the VM). The recording first failed on yapocis3's default-encoding file writes (cp1252 on Windows); it was done with `PYTHONUTF8=1`, and that bug is fixed in yapocis3 separately. The two `index.json` files were written with `\r\n` and are committed with `\n` (`.gitattributes`); the `.npz` files are byte-identical to the recording.

**Testing.** On the VM, dev `36e9b4f` with these fixtures: `cargo test --release --workspace --features yapocis/ocl,yapocis/text`: 95 passed, 0 failed, including the eight that had no fixtures (`parity_with_python_outputs`, `cnn_kernels_match_python`, `truetrace_gpu_segments_match_python` and the five graphics parity tests). These tests fail when they find no cases, so they compared PoCL results. They cover PoCL 7.2 named `cpu` only; the Linux host's PoCL still has none.

### 2026-10-26 — main merged into dev; bundle from yapocis3 dev `2909778` (Claude Opus 5.5)

**What the maintainer asked for.** "Move the pin" in [an application built on it and the research software's Rust engine] to the commit with the Windows fixes. Those repositories pin `dev`, which had diverged from `main` here and in yapocis3; the maintainer chose to merge main into dev in both.

**Defect: work aimed at the wrong branch.** The Windows fixes (#1) went to `main` while the downstream projects build from `dev`, and the FFT race they carried was already fixed on dev (yapocis3 `80884c3`, patched into dev's bundle by hand on 2026-10-22). Claude had not looked at dev; the mismatch surfaced only when `npexact`, which exists only on dev, failed to resolve at the main commit.

**What the AI did.** Merged main into dev (#2). Code (`typeset.rs`, `typed.rs`, `.gitattributes`, the freetype-sys patch) merged without conflicts. The bundle was not hand-merged: it was exported again from yapocis3 dev after that repository's own main-into-dev merge, and differs from dev's previous bundle only in the FFT sources and their hashes and the two HSI dispatch entries (checked structurally). `SOURCE` now names that commit, so `bundle-drift` can rebuild it. AI.md keeps both sides' entries; this entry followed in a second commit because the edit adding it failed and the merge was committed without it.

**Verification (the Linux test host).** `cargo test --workspace --features yapocis/ocl,yapocis/cuda` on the RTX 3080 (CUDA and NVIDIA OpenCL): 95 passed, 0 failed, including `parity_with_python_outputs`. `scripts/check-bundle.sh` against yapocis3 `2909778`: up to date; CI `build` and `bundle-drift` pass. Windows and Metal were not rerun for the merge.

### 2026-10-26 — Windows test failures fixed: bundle from yapocis3 #60, LF checkouts, `div` tolerance (Claude Opus 5.5)

**What the maintainer asked for.** "address the windows failures", which are the ones listed at the end of the previous entry. For the heap corruption the maintainer asked for the valgrind command line, ran it, and had the log read. Offered a test-side fix or a fix at the source, they chose "Fix at the source. Then address FFT, div test." A PoCL link failure that the first fixes exposed got "Apply workaround, test in isolation". Then CPMD.

**What the AI did.**

- **`.gitattributes` (`* text=auto eol=lf`).** Git for Windows defaults to `core.autocrlf=true`, so the bundle checked out with CRLF. `build.rs` embeds it with `include_str!`, and the generators slice it on newline-sensitive markers, so the source was cut short after its first kernel. This fixes the `lib::convolve` bundled-text failures.
- **Bundle re-exported from yapocis3 `5453d0b`** (the fixes themselves are recorded in yapocis3's AI.md). `SOURCE` records the provenance. Changes:
  - The FFT templates no longer race two work-items on one radix-2 butterfly. This caused the wrong `fft_roundtrip_and_peak` values.
  - `rgb2hsi3`/`hsi2rgb3` declare a per-pixel `dispatch_size`. The raw interface launched one work-item per float and wrote 3x past the output buffer: that was `STATUS_HEAP_CORRUPTION` in `tests/typed.rs`, and a PoCL abort under valgrind on Linux.
  - OpenCL `window`/`power_spectrum` no longer call `get_global_size()`, which PoCL 7.2 on Windows cannot link under `-cl-opt-disable`.
  - Parity fixtures were not re-recorded.
- **`tests/typed.rs` (~8 LOC).** `operators` is built with `-cl-fast-relaxed-math`, which allows `x / y` to be off by 2.5 ulp, and CPU OpenCL returns 21.499998 for 43 / 2. The `div` check now allows 3 ulp instead of requiring exact equality.

**Defects in AI-written code and testing.**

- Three of Claude's test runs on the Linux host left out `--features ocl`. Every test looped over zero devices and passed, and that included a `div` "pass" Claude nearly reported. Claude caught it from the 0.00 s run times. The figures below come from runs with the backend enabled.
- The tests open each backend's first device and ignore device selection. On the Linux host that is the P40, or PoCL when it is installed, and neither has fixtures. Parity was replayed by pinning to the RTX 3080 (`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=…`, and `OCL_ICD_FILENAMES` with an empty `OCL_ICD_VENDORS` directory). This limitation remains.

**Testing.**

- `cargo fmt --check` and `cargo clippy --workspace --all-targets --features yapocis/cuda,yapocis/ocl,yapocis/text -- -D warnings` are clean.
- RTX 3080 (`--features ocl,cuda,text`): all 56 tests pass. Parity replays 95 cases on CUDA and 95 on OpenCL, with no mismatches.
- PoCL on Linux and on the Windows VM (`--features ocl,text`): everything passes except the 8 tests that have no fixtures for a CPU device (`cnn_kernels_match_python`, five graphics parity tests, `parity_with_python_outputs`, `truetrace_gpu_segments_match_python`).

### 2026-10-25 — `text` builds on Windows: patched freetype-sys, C `long` widths in typesetting (Claude Opus 5.5)

**What the maintainer asked for.** A Windows 11 development VM for porting this stack, then, of the fixes offered for the first Windows build failures: "1,2,4", meaning fork freetype-sys with the fix, consume the fork through `[patch]`, and fix the type errors here. They ruled out proposing the change upstream: "many repos don't want AI proposing changes."

**What the AI did.**

- **`Cargo.toml` (~6 LOC):** `[patch.crates-io] freetype-sys` points at the maintainer's fork (`seantrue/freetype-sys`, rev `900ebc5`). The published 0.23.0 compiles its bundled libpng with `-I libz-sys/src/zlib`, a path that exists only in a git checkout, so MSVC stops on `zlib.h`; the fork takes zlib's headers from libz-sys (`DEP_Z_INCLUDE`). The fork carries its own AI.md entry.
- **`typeset.rs` (~16 LOC changed):** FreeType's `FT_Fixed`/`FT_Pos` are C `long`, 64-bit on Linux and macOS but 32-bit on Windows. The rotation matrix now casts to `FT_Fixed`, and kerning/advance values widen to `i64` through a small `wide()` helper.

**Defects in AI-written code, caught by clippy before commit.** The first version used `i64::from(...)` inline and was described to the maintainer as compiling cleanly everywhere; on Linux, where the value is already `i64`, clippy's `useless_conversion` rejects it under `-D warnings`. The second attempt, `as i64`, failed the same way (`unnecessary_cast`). The `wide()` helper scopes one `#[allow(clippy::useless_conversion)]` with the reason.

**Testing.** On the Linux host: `cargo fmt --check` and `cargo clippy --workspace --all-targets --features yapocis/cuda,yapocis/ocl,yapocis/text -- -D warnings` are clean, and `cargo test --release` with the same features passes (72 tests), including `typeset_parity` ("12 text cases match FreeType output"). On the Windows VM (PoCL CPU OpenCL), everything now compiles and links; `typeset_parity` cannot run there because no parity fixtures exist for the `ocl/cpu` device, so the Windows typesetting path is compile-checked only.

**Found on Windows and not fixed here** (`cargo test --release --features yapocis/ocl,yapocis/text --no-fail-fast`, 13 failures plus one crash): the bundled-text comparisons in `lib::convolve` see the bundled source cut short after its first kernel; `fft_roundtrip_and_peak` gets wrong values (`0.5878 vs -42.44+168.97i`); `tests/typed.rs` dies with `STATUS_HEAP_CORRUPTION`; the remaining parity tests stop on missing `ocl/cpu` fixtures. These are the first items of the Windows port.

### 2026-10-23 — Pillow's resize, exact CNN preprocessing, numpy's complex abs, and the FFT race (Claude Opus 5.5)

**What the maintainer asked for.** "Port all the nodes": the local engine of an application built on it, on the research software's Rust engine, with every node bit-exact against its Python engine.

**What the AI did.**
- **`lib/pil.rs` (355 lines, new).** Pillow's resize, made exact for Pillow's two paths:
  - 8-bit images use its fixed-point BILINEAR and LANCZOS resampler (`resize`).
  - Float images use `resize_f32`. Pillow fuses the multiply-add in the vertical pass but not the horizontal one, and the port does the same.
  - It also has `to_luma` and `Filter`.
- **`lib/cnn.rs`, `resnet50.rs`, `vgg16.rs`.** ImageNet preprocessing exact with yapocis3's (Pillow resize and the same float order), plus `predict_array` for that application's Classify node.
- **npexact.** `cabs_f32` matches numpy's SIMD complex `abs`, which uses a fused multiply-add. Also a `hist.rs` helper and a fix to `random` seeding.
- **The FFT bundle kernels** carry yapocis3's fix (80884c3 on dev): one work-item per radix-2 butterfly (two raced on one pair, so batch FFTs varied run to run), and the radix-2 path only for power-of-two lengths. `bundle/SOURCE` records the patch.
- **`truetrace.rs`.** `off_field_iso` uses `contains`, for this toolchain's clippy. The behaviour is the same.

**Testing.**
- `cargo test --release --workspace --features yapocis/ocl,yapocis/metal` passes on the M4, and clippy is clean.
- That application's exact cases cover resize, Classify preprocessing, FFT magnitude and inverse FFT against its Python engine.
- The CUDA FFT kernel has not yet been run on CUDA.

**Defect record.**
- The first float resize fused both passes, and that application's cases caught the mismatch.
- The FFT magnitude first used a plain `hypot`; the exact digests showed numpy's FMA.
- The FFT race itself predates this work. A bit-exact digest that changed between runs exposed it.

**LOC (measured):** `pil.rs` +355, `cnn.rs` +31/−14, `imageops.rs` +17/−12, `resnet50.rs` and `vgg16.rs` +14 each, npexact +53/−2, bundle kernels +14/−14.

### 2026-10-22 — truetrace on CUDA no longer transposed: vendored kernel and RTX 3080 fixtures (Claude Opus 5.5)

Yapocis3's CUDA truetrace kernel addressed `x` as the fast axis while its wrapper passes `(W, H)` arrays with `x` slow, so on CUDA every traced shape came out transposed (recorded in Yapocis3's AI.md, fixed on its `dev` branch in `a42bfab`). This repository vendors that kernel, so the Rust port had the same bug. It showed when the Rust worker's CUDA dry run on the Linux test host was compared with OpenCL.

- `crates/yapocis/bundle/cuda/truetrace.cu` and its sha256 in `manifest.json` are re-exported from Yapocis3 `dev`; no other bundle file changed.
- The RTX 3080's truetrace library fixtures (`parity/lib/cuda/nvidia-geforce-rtx-3080/truetrace.*` and their `index.json` entry, other generators untouched) were re-recorded on the Linux test host with `yapocis-tools bundle --parity-lib cuda --generators truetrace`. The old ones had recorded the transposed output, and also predated the scanline fill and exact chaining.

**Defect record.** The CUDA fixtures were recorded on 2026-10-19 from the transposing kernel, so a CUDA parity replay would have enforced the bug. They had not been replayed on the Linux test host since the truetrace changes.

### 2026-10-21 — truetrace: exact chaining and `off_field_iso` (Claude Opus 5.5)

**What the maintainer asked for.** "Defaut to .75, fix in yapicis-rs": mirror Yapocis3's fix for truetrace above iso 0.5, where 0.25 px endpoint snapping fused the two outlines of 1 px strokes into black wedges.

**What the AI did.**

- `lib/truetrace.rs`: endpoints chained by exact keys, `TraceParams::default()` with `chain_tol_px: 0.0`, and `off_field_iso`, all as in Yapocis3 (on its `dev` branch).
- The truetrace parity fixtures (OpenCL and Metal on the M4 Max) were regenerated from Yapocis3 with 1 px stroke cases at iso 0.75 and 1.0. `tests/processing.rs` and `tests/truetrace_stages.rs` follow (iso 0.75, tolerance 0).

**Verification.** On commit (2026-10-22) the suite on OpenCL (`--features yapocis/ocl`) passed: 92 tests, none failed. `convolve` and `fft_analysis` fail only under `YAPOCIS_PARITY_EXACT=1` (last-bit differences, also without this change) and pass at the normal tolerance.

### 2026-10-21 — npexact, bundle codegen as a library, truetrace scanline fill, image helpers (Claude Fable 5.1)

**What the maintainer asked for.** The research software's Rust engine, with the decision that numpy-exact numerics live here, proven by fixtures numpy itself records.

**What the AI did.** This entry is reconstructed from that session's report (`rustport_status_20261021.md` and `rustport_spikes_20261021.md` in the research software's `claude-debug/`); it was written when the work was first committed on 2026-10-22.

- **`crates/npexact`** (new, ~4,800 lines with tests) ports numpy 2.5.3's host numerics bit for bit:
  - `SeedSequence`, `PCG64` and the `Generator` draws, the ziggurat included;
  - pairwise `sum`/`mean`/`var`/`std` and `reduceat`;
  - quantiles and medians;
  - `histogram`, `linspace`, `interp` and `cumsum`;
  - numpy's own float32 SIMD `sin`/`cos` and the `tanh`s;
  - `math.fsum`.
  
  The host's fused-multiply-add policy is a parameter. It is proven by fixtures from Yapocis3's `bundle --host-fixtures`.
- **`yapocis-bundle::codegen`** (new, ~460 lines): the typed-interface generator moved out of `yapocis/build.rs` (409 lines fewer there), so the research software's Rust engine generates its own bundle's API the same way. `Interface::manifest()` lets each bundle carry its own manifest.
- **`lib/truetrace.rs`:** float64 `fsum` geometry and the even-odd scanline fill (`fill_polygons`), matching Yapocis3. The earcut and graphics-kernel path was dropped because the C++ and Rust earcut libraries triangulate differently. New fixtures: `truetrace.fill.npz`.
- **`lib/image.rs`:** `normalize` and `align_image`, as `yapocis.utils.basic` has them.
- **Tests:** `cnn`, `convolve`, `graphics`, `processing` and `tests/common` adjusted for per-device fixtures and the new cases.

**Defects.** That session's report does not itemise its defects.

### 2026-10-20 — Machine names replaced with generic descriptions (Claude Opus 5.5)

The maintainer asked for the names of their two machines to be replaced in the repository: one becomes "the Linux host" and the other "the M4 MacBook". The change covers 16 lines in `AI.md`, `CLAUDE.md`, `bundle/SOURCE`, the CI workflow and two comments in `yapocis-rt`. The README never named them. Two matches were left alone, because they are an ImageNet class label in the VGG16 and ResNet50 `classes.txt` files, not a machine. Only text and comments changed.

### 2026-10-19 — Repository prepared for its first commit (Claude Opus 5.5)

**What the maintainer asked for.** "Best way to make yapocis-rs ready for checkin as a separate project and git repo (private)?", then, on Claude's seven-step answer: "do 1-5. For 6, do not enable MacOS CI at all. Then 7."

**What the AI did.**

- **Bundle provenance:** the exporter was committed to Yapocis3 first (`d0fc1ef`, PR #54; that repository's AI.md has the entry). The bundle was regenerated from that commit, and `crates/yapocis/bundle/SOURCE` pins it by SHA, which CI's drift job installs. No tag was made. Before merging, the PR was rebased onto `main` to resolve an `AI.md` conflict, which rewrote the commit as `a9aba38`. Claude had told the maintainer the rebase would keep the pinned SHA, which was wrong; the maintainer then said "Merge and fix", and `SOURCE` now pins `a9aba38`, which is on Yapocis3's `main` through merge commit `2940fee`. The rebase changed only Yapocis3's `AI.md`, not the exporter. The regenerated manifest, sources and derivation fixtures were byte-identical to the vendored ones, so only the parity fixtures changed. Exports on the M4 MacBook (macOS) and the Linux host were also identical except for `yapocis_version`, which is read from the installed package metadata; the Linux host's venv has an old 0.3.8 install, so the vendored manifest is the M4 MacBook's (1.0.0).
- **Per-device parity fixtures:** fixtures moved from `parity/<backend>/` to `parity/<backend>/<device>/` (and the same under `parity/lib/`). The test helpers open the backend's default device, take its name as a directory slug (`device_slug`, matching the Python exporter's rule, with a unit test), and skip with a message when nothing was recorded on that device. Sets are vendored for the Apple M4 Max (Metal, OpenCL) and the RTX 3080 (CUDA, NVIDIA OpenCL).
- **Cleanup:** the throwaway Phase 0 `spike/` crate left the workspace (archived in Yapocis3's untracked `claude-debug/rust_port_spike/`). Added `publish = false` on the three crates, `.idea/` in `.gitignore`, `cargo fmt` across the workspace (2 files were unformatted), this ledger and `CLAUDE.md`.
- **CI actions on Node 24** (maintainer: "bump the actions to Node 24 versions", after GitHub warned that `checkout@v4` and `setup-python@v5` target the deprecated Node 20): now `actions/checkout@v7` and `actions/setup-python@v7`, checked to declare `using: node24`. `Swatinem/rust-cache@v2` already runs on Node 24, and `dtolnay/rust-toolchain` is a composite action.
- **CI:** Linux only, as the maintainer specified. It builds the OpenCL and CUDA backends, runs clippy with `-D warnings`, rustfmt and the device-free tests, and checks the bundle for drift. It installs `ocl-icd-opencl-dev` because `opencl3` links `libOpenCL` at build time.

**Verification.**

- 72 of 72 tests pass on the M4 MacBook (Metal, OpenCL) and on the Linux host (CUDA, NVIDIA OpenCL) against the vendored per-device fixtures. That includes the slug test, and the two cross-device failures below no longer occur.
- `scripts/check-bundle.sh` reports the bundle up to date against `d0fc1ef`; after the re-pin, CI's drift job checks it against `a9aba38`.
- On the Linux host, `cargo fmt --check`, clippy with `-D warnings` (OpenCL, CUDA), the device-free tests and `cargo doc` all pass with the CI commands. `cargo doc` had 2 warnings (an unescaped `[2]` and a redundant link target), both fixed. The workflow itself had not run on GitHub at the time of writing.

**Defects in AI-written code.**

- The parity fixtures were keyed by backend only. OpenCL fixtures recorded on the Apple M4 Max failed two tests on NVIDIA's OpenCL (`parity_with_python_outputs`: one Mandelbrot pixel at 6 vs 7 iterations; `simplex_matches_python`: `noise3d` element 223). This was caught by running the suite on the Linux host. With fixtures recorded on the RTX 3080 both tests pass, so it was a cross-device comparison rather than a runtime bug. The per-device layout above fixes it.
- The Python parity exporter recorded the CUDA device as `<bound method name of <pycuda._driver.Device ...>>` (pycuda's `Device.name` is a method). This was caught by reading `index.json` while designing the per-device layout, and fixed in Yapocis3.
- The `text` feature's comment in `crates/yapocis/Cargo.toml` said it needed the system FreeType library, but the dependency builds FreeType from source (`bundled`). This was caught while writing the CI install step, and the comment was corrected.
- The drift check compared exported files byte for byte, which made it flaky. On one hosted runner, the same Yapocis3 commit, Ubuntu image, CPython 3.13.16 and numpy 2.5.4 rendered some Gaussian weights one digit apart in the 17th significant digit (`0.0028602900165330333` vs `…338`). The weights come from numpy `exp`/`sum`, whose SIMD paths depend on the CPU. A rerun on the same commit passed; the runner's CPU was not recorded. It was caught by CI on the action-bump commit. The maintainer chose "Tolerate drift" over making the Python weights deterministic. `scripts/compare-bundle.py` now rounds float literals to 12 significant digits before comparing (the kernels compute in float32) and compares everything else exactly. The first version of that fix still failed in CI, because the manifest's per-source SHA-256 changes with the same noise. The scratch test had edited a source without updating its hash, which a real export never does. Hashes are now left out of the comparison, and each vendored hash is checked against its vendored file instead. The scratch test now updates the hash with every source edit. It checks that the CI last-digit change passes, and that a 6th-digit weight change, an integer index change, a text change, an extra file, a missing file and a stale vendored hash each fail.
- The new workflow's first run on GitHub failed before starting. The drift job's `run:` line was a plain YAML scalar containing `ref: `, which YAML reads as a mapping. It was caught by GitHub ("workflow file issue") and confirmed with a YAML parser. The command is now a block scalar, and the file is parsed before each push.
- The removed CI workflow had never run. It listed a macOS job and the `spike` crate's features, and pinned the drift job to Yapocis3 `main`, which did not yet have `yapocis-tools bundle`, so the drift job would have failed on the first push.

### 2026-10-19 — Benchmarks against Python, buffer reuse, host-output copy, resident arguments, `set_margin` (Claude Opus 5.5)

**What the maintainer asked for.** In order: "Do timing (performance) comparisons between pure rust+yapocis-rs and python+yapocis"; "Fix Large arrays on Linux are slower in Rust; address GPU buffer reuse (binding array<->buffer)"; "We shouldn't be writing when a "resident" marked argument is used"; "Rerun the timing comparison with the resident change"; "Benchmark a more complex case where residence should make a difference."

**What the AI did.** Matched Rust and Python benchmark harnesses and the reports live in Yapocis3's `claude-debug/` and are not part of this repository. Changes here:

- **`HostData`** (`yapocis-rt/src/host_data.rs`, new): `out_like` results are downloaded once into a `Vec` of the element type, and the typed layer takes that `Vec` without copying it. Large outputs come from `alloc_zeroed`. A transparent-huge-page hint is available behind `YAPOCIS_HUGE_PAGES=1` and is off by default.
- **`BufferCache`** (`yapocis-rt/src/buffer_cache.rs`, new): each device keeps a cache of device buffers keyed by host address and length, plus same-length reuse. Buffers are checked out for the duration of a call, asynchronous calls bypass the cache, the cache is bounded by `YAPOCIS_BUFFER_CACHE_MB` and 64 entries, and `Device::purge_buffers` / `buffer_cache_stats` expose it.
- **Resident parameters** accept only device buffers. A host array is an `ArgKind` error instead of an upload on every call; this is the Rust counterpart of Python's `id(array)` binding without the risk of a reused address.
- **OpenCL device enumeration** is serialised by a process-wide lock.
- **`set_margin`** fills the four border slices instead of visiting every pixel.
- **Tests:** two `BufferCache` unit tests; `buffer_cache_on_every_available_backend`, `resident_parameters_are_never_uploaded` and `set_margin_touches_exactly_the_border`.

**Results.** Measured against Python on the same devices, Rust is as fast or faster in every steady-state case except CUDA `operators.add` 2048², which is about 6% slower (9.4 ms vs 8.9 ms over 8 repeats; cause not found). ResNet50 runs 7.4x faster on CUDA and 8.8x on OpenCL. Ten resident operator stages run 12x to 18x faster than the same stages with host arrays on the RTX 3080.

**Defects in AI-written code, and how each was caught.**

- **Double host copy on outputs.** Every `out_like` output was downloaded into a `Vec<u8>` and then copied into a `Vec<T>`. Writing 16 MB into fresh pages costs about 11 ms in page faults, so Rust was 3x slower than Python on CUDA for large arrays (`operators.add` 2048²: 28.4 ms vs 9.4 ms). Caught by the first benchmark run.
- **Huge-page hint enabled by default.** The first version of the fix turned the hint on. On the Linux host (`defrag=madvise`) it made some processes stall in synchronous compaction: 220 ms instead of 43 ms per 64 MB output, with 377 `compact_stall`s per run. Caught by bimodal benchmark runs; the hint is now opt-in.
- **pocl segfault.** Running the tests with `ocl` on the Linux host segfaulted about 1 run in 7, inside pocl's `clGetDeviceInfo`, while parallel test threads enumerated devices. Caught on the first OpenCL run there; the open lock fixed it (0 failures in 30 runs).
- **Resident parameters written on every call.** The untyped API uploaded a host array passed to a `resident` parameter on every call. Caught by the maintainer.
- **`set_margin` visited every pixel.** It visited every pixel with a bounds-checked write: 12.9 ms at 2048² on the Linux host and 4.1 ms on the M4 MacBook, now 0.66 ms and 0.15 ms. Caught by a per-stage timing of `zcsdog`.

**Found and not changed (library behaviour shared with Python).**

- `Gaussian::zcsdog`'s host and resident forms give different edge maps for about 0.45% of pixels. The two blur kernel families treat the image border differently, and the cleared margin is sized for the smaller kernel only.
- Python documents a 256-point limit for `fft.batch_forward` but does not enforce it; Rust rejects larger sizes.
- The first CUDA call after load takes 10.9 ms in Rust and 1.1 ms in Python. The likely cause is the driver compiling PTX on first use; this is not verified.

**Verification.** 71 of 71 tests pass on the M4 MacBook (Metal, OpenCL) and on the Linux host (CUDA, NVIDIA OpenCL, with OpenCL fixtures recorded there). Clippy is clean on both.

### 2026-10-18 — The port: bundle crate, runtime, generated API and library ports (Claude Opus 5.5)

**What the maintainer asked for.** An evaluation of how to run the yapocis kernels from Rust with no Python at runtime, then the implementation of the plan that came out of it. The evaluation report is in Yapocis3, `claude-debug/rust_port_evaluation_2026-10-18.md`.

**What the AI did.** Lines measured on 2026-10-19 over the whole repository (both sessions' work), excluding the vendored bundle and fixture data:

- `yapocis-bundle`: manifest schema, derivation and dispatch evaluation (~1,010 LOC; ~250 LOC of tests against Python's derivation fixtures).
- `yapocis-rt`: the OpenCL (`opencl3`), Metal (`objc2-metal`) and CUDA (`cudarc`, NVRTC) backends, the program cache and launches (~2,490 LOC; ~340 LOC of tests).
- `yapocis`: `build.rs` generating one typed struct per interface (~420 LOC), the library ports under `lib::*` (~7,350 LOC), integration and parity tests (~2,630 LOC), and examples mirroring the Python ones (~3,730 LOC).

**Defects.** Defects found and fixed during the initial port were not itemised at the time and are not reconstructed here.
