# zulm: roadmap

Status: draft 2026-10-14; re-planned 2026-12-04. Implements
[design.md](design.md).
Target: v0.1.0, the first release: r-universe first, CRAN deferred
(2026-12-18, Stage 19).
Tracking: [v0.1.0 (#1)](https://github.com/pedrobtz/zulm/issues/1), with one
sub-issue per stage; [CRAN-submission (#17)](https://github.com/pedrobtz/zulm/issues/17).

v0.1.0 carries everything zuflow 0.1.0 and zutsfm 0.1.0 need (design D27):
the training substrate, the forward-only operations and weight formats of
pretrained inference, state tensors, and Arrow batches. Only the `zuexact`
lookup, the FFT and sorting wait for 0.2. The re-plan of 2026-12-04
adds exact training resumption (D42).

Where the package is on 2026-10-14: a `usethis` skeleton with placeholder
`DESCRIPTION` fields, one empty C file, one placeholder test, an
`R-CMD-check` workflow that already calls `pedrobtz/r-actions`, coverage
and pkgdown workflows, and the design. Nothing of the design is built.

**Re-plan, 2026-12-04.** Stages 0 to 14 are merged, but the submission
waits for `zurand`, which is not on CRAN yet. So 0.1.0 grows instead of
waiting. Upstream ggml has released `v1.2.0` since the `v0.26.0` pin.
That release fixes three of the vendored patches and adds backward
passes for `TANH` and `CONCAT`. Stage 15 moves to it (design D43).
Stage 16 adds exact training resumption (D42), which was listed under
Later. The roadmap then closes as the current process asks: an
`Assurance` stage (there is no `.agents/assurance.md` yet), `Full CI`,
readiness again, and a `Review` stage. Stage 14's unfinished items
move to Stages 19 and 20. Stages 0 to 14 predate CI tiers, so their
CI column shows `—`.

## Stages

| Stage | Title | CI | Issue | Pull request | Done |
| --- | --- | --- | --- | --- | --- |
| 0 | [Package identity](#stage-0--package-identity) | — | [#2](https://github.com/pedrobtz/zulm/issues/2) | [#19](https://github.com/pedrobtz/zulm/pull/19) | 2026-10-14 |
| 1 | [Vendored ggml and the CPU-dispatch go/no-go](#stage-1--vendored-ggml-and-the-cpu-dispatch-gono-go) | — | [#3](https://github.com/pedrobtz/zulm/issues/3) | [#21](https://github.com/pedrobtz/zulm/pull/21) | 2026-10-14 |
| 2 | [Tensors, types, store and GGUF](#stage-2--tensors-types-store-and-gguf) | — | [#4](https://github.com/pedrobtz/zulm/issues/4) | [#22](https://github.com/pedrobtz/zulm/pull/22) | 2026-10-14 |
| 3 | [Graphs, operations, forward and validation](#stage-3--graphs-operations-forward-and-validation) | — | [#5](https://github.com/pedrobtz/zulm/issues/5) | [#24](https://github.com/pedrobtz/zulm/pull/24) | 2026-10-14 |
| 4 | [Autograd, trainer and optimisers](#stage-4--autograd-trainer-and-optimisers) | — | [#6](https://github.com/pedrobtz/zulm/issues/6) | [#25](https://github.com/pedrobtz/zulm/pull/25) | 2026-10-14 |
| 5 | [zurand in graphs and per-row loss sums](#stage-5--zurand-in-graphs-and-per-row-loss-sums) | — | [#7](https://github.com/pedrobtz/zulm/issues/7) | [#26](https://github.com/pedrobtz/zulm/pull/26) | 2026-10-14 |
| 6 | [Modules, the driving model and PyTorch fixtures](#stage-6--modules-the-driving-model-and-pytorch-fixtures) | — | [#8](https://github.com/pedrobtz/zulm/issues/8) | [#27](https://github.com/pedrobtz/zulm/pull/27) | 2026-10-14 |
| 7 | [Thread pool, interrupts, fork and determinism](#stage-7--thread-pool-interrupts-fork-and-determinism) | — | [#9](https://github.com/pedrobtz/zulm/issues/9) | [#28](https://github.com/pedrobtz/zulm/pull/28) | 2026-10-14 |
| 8 | [safetensors and weight types](#stage-8--safetensors-and-weight-types) | — | [#10](https://github.com/pedrobtz/zulm/issues/10) | [#29](https://github.com/pedrobtz/zulm/pull/29) | 2026-10-14 |
| 9 | [State tensors and the graph cache](#stage-9--state-tensors-and-the-graph-cache) | — | [#11](https://github.com/pedrobtz/zulm/issues/11) | [#30](https://github.com/pedrobtz/zulm/pull/30) | 2026-10-14 |
| 10 | [Flash attention](#stage-10--flash-attention) | — | [#12](https://github.com/pedrobtz/zulm/issues/12) | [#31](https://github.com/pedrobtz/zulm/pull/31) | 2026-10-14 |
| 11 | [Arrow batches](#stage-11--arrow-batches) | — | [#13](https://github.com/pedrobtz/zulm/issues/13) | [#32](https://github.com/pedrobtz/zulm/pull/32) | 2026-10-15 |
| 12 | [The C table and the zutsfm proof](#stage-12--the-c-table-and-the-zutsfm-proof) | — | [#14](https://github.com/pedrobtz/zulm/issues/14) | [#33](https://github.com/pedrobtz/zulm/pull/33), [#34](https://github.com/pedrobtz/zulm/pull/34) | 2026-10-15 |
| 13 | [Fuzzing, benchmarks and documentation](#stage-13--fuzzing-benchmarks-and-documentation) | — | [#15](https://github.com/pedrobtz/zulm/issues/15) | [#34](https://github.com/pedrobtz/zulm/pull/34) | 2026-10-15 |
| 14 | [v0.1.0 readiness](#stage-14--v010-readiness) | — | [#16](https://github.com/pedrobtz/zulm/issues/16) | [#36](https://github.com/pedrobtz/zulm/pull/36) | 2026-10-16 |
| 15 | [ggml v1.2.0](#stage-15--ggml-v120) | full | [#44](https://github.com/pedrobtz/zulm/issues/44) | [#51](https://github.com/pedrobtz/zulm/pull/51) | 2026-12-04 |
| 16 | [Optimiser state and exact resumption](#stage-16--optimiser-state-and-exact-resumption) | full | [#45](https://github.com/pedrobtz/zulm/issues/45) | [#53](https://github.com/pedrobtz/zulm/pull/53) | 2026-12-04 |
| 17 | [Assurance](#stage-17--assurance) | quick | [#46](https://github.com/pedrobtz/zulm/issues/46) | [#62](https://github.com/pedrobtz/zulm/pull/62), [#63](https://github.com/pedrobtz/zulm/pull/63) | 2026-12-05 |
| 18 | [Full CI](#stage-18--full-ci) | full | [#47](https://github.com/pedrobtz/zulm/issues/47) | [#66](https://github.com/pedrobtz/zulm/pull/66) | 2026-12-05 |
| 19 | [v0.1.0 readiness, again](#stage-19--v010-readiness-again) | full | [#48](https://github.com/pedrobtz/zulm/issues/48) | [#116](https://github.com/pedrobtz/zulm/pull/116) | 2026-12-18 |
| 20 | [Review](#stage-20--review) | full | [#49](https://github.com/pedrobtz/zulm/issues/49) | [#111](https://github.com/pedrobtz/zulm/pull/111) | |

Stages 1 to 7 are the training substrate, in dependency order with the
riskiest first: Stage 1 is a go/no-go that can change the design before
any R surface is written. Stages 8 to 11 are the inference and data
pieces the consumers need; 12 proves both consumers can build on the
result; 13 and 14 close the release.

## Stage 0 — Package identity

**Issue.** [#2](https://github.com/pedrobtz/zulm/issues/2), sub-issue of
[v0.1.0](https://github.com/pedrobtz/zulm/issues/1).

**Goal.** The skeleton describes the real package and carries the
family's conventions, so every later pull request is checked by the
same CI.

**Work.**
- `DESCRIPTION`: `Title` ("Tensor Graphs, Training and Inference on
  'ggml'"), a `Description` paragraph after design §1, `Authors@R` with
  Pedro Baltazar as `aut`, `cre`, `cph` (the vendored copyright holders
  join in Stage 1), `Depends: R (>= 4.1)`, `Imports: zurand, zujson`,
  `LinkingTo: zurand`, `Suggests: testthat (>= 3.0.0), withr, nanoarrow`,
  `SystemRequirements: C++17`, `Language: en-GB`, `URL` and `BugReports`.
  `Remotes: pedrobtz/zurand` until zurand is on CRAN, removed in Stage 14.
- `CLAUDE.md` from `templates/package-CLAUDE.md` in `pedrobtz/packages`,
  linking `design.md` and this roadmap and stating that the design
  outranks it.
- `README.md`: the one-line statement of design §1 and the two use
  cases; the placeholder example removed.
- The `stage` label, the `v0.1.0` parent issue and the stage sub-issues
  (created by the roadmap skill).
- `.Rbuildignore` already excludes `.agents`; the `R-CMD-check`,
  `coverage` and `pkgdown` workflows already call r-actions and stay.

**Exit criteria.**
- `R CMD check` passes on every r-actions leg with the skeleton.
- No placeholder text remains in `DESCRIPTION` or `README.md`.
- `CLAUDE.md` exists, follows the template, and links the design and the
  roadmap.

**Design.** §1, §3 (the position table), §13.3 (what `DESCRIPTION`
declares).

## Stage 1 — Vendored ggml and the CPU-dispatch go/no-go

**Issue.** [#3](https://github.com/pedrobtz/zulm/issues/3), sub-issue of
[v0.1.0](https://github.com/pedrobtz/zulm/issues/1).

**Goal.** Upstream ggml's CPU subset builds inside the package on every
CI leg, as several ISA variants chosen at load, with hidden symbols and
no CRAN flag or pragma NOTE; or the design records that it cannot and
takes the documented fallback. Nothing else is built until this is
settled.

**Work.**
- `tools/vendor-ggml`: clone the pinned tag (`v0.26.0`), copy the file
  list of design §9.1, strip the diagnostic pragmas of §9.2, apply
  `tools/patches/*.patch`, write `ggml-version.h` and
  `src/ggml/VERSION` with tag, commit, patch list and per-file SHA-256.
- Patches P1, P2 and P7 drafted under `tools/patches/` with upstream
  pull requests opened and their links recorded in design §9.3; P5 if
  the backtrace symbols cannot otherwise be kept out of the object.
- `src/Makevars` and `src/Makevars.win` per design §13.4: visibility
  macros from `Makeconf`, the `ZULM_CFLAGS` and `ZULM_CXXFLAGS` hooks on
  Unix only, no token that R's Makevars check rejects; the variant
  rules of §13.1 (`baseline`, `sse42`, `avx2` on x86-64, one on arm64,
  `native` when a hook is set); `SystemRequirements: GNU make` declared
  if the rules need it.
- The force-included header: `#pragma GCC target` for GCC,
  `#pragma clang attribute push` for clang, the ISA macros defined when
  the compiler does not, skipped when the command line already defines
  them; `#pragma GCC optimize("unroll-loops")`; `-fexceptions` and
  `-fvisibility=hidden` reached without a `PKG_*FLAGS` token.
- `src/install.libs.R` installing every variant and recording the
  hooks; the probe DLL and `.onLoad` choosing a variant with
  `__builtin_cpu_supports()`; `zulm_info()` reporting tag, commit,
  patches, variant and flags.
- `zlm_compat.h` redirecting stdio to the log buffer (§9.2); the C++
  shim skeleton with the abort callback of §13.2, and the test that a
  thrown assertion is caught on Linux and macOS, with the Windows (SEH)
  outcome recorded.
- Symbol audit on Linux, macOS and Windows (`nm -D`, `nm -gU`,
  `objdump -p`): only `R_init_*` exported.
- Measurements on the AVX2 runner for the `avx2` variant against a
  `-mavx2` build under GCC and clang, the unrolling pragma against
  `-funroll-loops`, llamafile kernels on and off (speed and thread
  invariance), Windows `avx2` under Rtools (loads, or the `sse42`
  fallback), ggml's Win32 threading under Rtools, and install time and
  size; all recorded in design §12 and §13.1.
- Workflows: `build-flags` (fails on the non-portable-flag NOTE and any
  compiled-code NOTE) and `portability` (builds with the hooks set),
  both through r-actions as zufft's are.

**Exit criteria.**
- `R CMD check --as-cran` is clean on every r-actions leg, including
  x86-64 macOS, with no non-portable-flag NOTE and no pragma NOTE; the
  `abort` symbol NOTE, if it remains, is documented in design §13.2.
- `.onLoad` loads the right variant on each runner, and
  `options(zulm.variant =)` forces another.
- The `avx2` variant is within 15 % of the `-mavx2` build under GCC and
  under clang, or the shortfall and the fallback decision are written
  into design §13.1.
- Every variant's shared object exports only its `R_init_` symbol on
  Linux, macOS and Windows.
- `tools/vendor-ggml` reproduces `src/ggml/` byte for byte, and a test
  finds no diagnostic pragma under it.
- P1, P2 and P7 name their upstream pull requests.
- `build-flags` and `portability` are green.

**Design.** §9, §12, §13.1 to §13.4; decisions D2, D3, D9, D10, D28,
D29, D40, D41; open question 7.

**Deviations (2026-10-14).** P1, P2 and P7 are drafted in
`tools/patches/drafts/` but their upstream pull requests are not opened:
that is the maintainer's action, so the criterion "P1, P2 and P7 name
their upstream pull requests" moves to Stage 4, which vendors them.
Patch P8 (C23 `static_assert`) was needed for the clang legs and is
vendored ahead of its upstream pull request (design §9.3). `abort` is
not linked at all (design §13.2), so no NOTE needs documenting.
`build-flags` and `portability` are local workflows, as zufft's are;
r-actions has no reusable version of them.

## Stage 2 — Tensors, types, store and GGUF

**Issue.** [#4](https://github.com/pedrobtz/zulm/issues/4), sub-issue of
[v0.1.0](https://github.com/pedrobtz/zulm/issues/1).

**Goal.** A parameter store holds named f32, f16 and bf16 tensors in one
backend buffer, moves data to and from R arrays without reordering, and
persists as GGUF.

**Work.**
- `zl_params()`, `zl_param()` with `init` and `type`, the `zl_init_*()`
  constructors (normal and uniform draws through zurand's R API under
  the parameter's name, the counter layout of §7.2 fixed here and
  reused in Stage 5), `zl_param_get()`, `zl_param_set()`,
  `zl_param_names()`, `zl_param_count()`, `zl_param_tensor()`.
- R doubles to f32 with `zulm_range_warning`, f16 and bf16 through
  ggml's row converters, i32 index arrays refusing `NA`; dims up to
  four; `R_xlen_t` to `int64_t` with no `int` between.
- `zl_save()` and `zl_load()` on GGUF with metadata; `type` on save.
- External pointers with finalisers, the memory cap
  `getOption("zulm.max_bytes")`, `zulm_memory_error`,
  `zulm_stale_error` after `saveRDS()` or fork.
- The condition hierarchy of design §10 (every class defined, even
  those first signalled later).

**Exit criteria.**
- Round trips array to store to array at f32, f16 and bf16 are exact
  for f32 and within the type's rounding otherwise.
- GGUF files written by zulm are read by upstream's `gguf` Python
  package in CI, and files it writes are read by `zl_load()`.
- Hostile input (wrong types, `NA`, more than four dims, zero-length
  dims, freed objects, reloaded objects) raises the documented classes
  and never reaches a ggml assertion.
- Exceeding the memory cap is `zulm_memory_error` with the two byte
  counts.

**Design.** §5.1 (store and persistence), §6.1, §6.6, §10; D13, D22.

**Deviations (2026-10-14).** A store is a list of allocation batches,
each with its own buffer, rather than one buffer (design §4, §6.6
revised): tensors then never move, so a graph built on a store stays
valid when parameters are added. Stores survive `fork()`; only objects
that own threads (Stage 7) become stale in a child. `zl_load()` widens
every tensor to f32 here; Stage 8 adds keeping f16 and bf16.

## Stage 3 — Graphs, operations, forward and validation

**Issue.** [#5](https://github.com/pedrobtz/zulm/issues/5), sub-issue of
[v0.1.0](https://github.com/pedrobtz/zulm/issues/1).

**Goal.** An R function builds a graph once per input shape from the
full operation set of design §5.3, including the forward-only
operations and both rotary conventions, and `zl_forward()` runs it any
number of times; every argument ggml would assert on is validated first,
and an assertion during construction is a catchable R error.

**Work.**
- `zl_graph()`, `zl_int()`, `zl_forward()`, `zl_graph_info()`; the
  three contexts of §4 (store, static inputs, compute); named outputs
  flagged; inputs rewritable between runs.
- Every operation of §5.3: arithmetic and reductions, `zl_cumsum()`,
  activations including forward-only `zl_gelu()`, `zl_sigmoid()`,
  `zl_tanh()`, `zl_swiglu()`, products and shape, `zl_concat()`,
  `zl_pad()`, `zl_get_rows()`, `zl_where()`, `zl_clamp()`, `zl_tri()`,
  `zl_softmax()` with broadcast masks, `zl_causal_mask()`, `zl_rope()`
  in both modes with partial `n_dims`, the norms, the losses,
  `zl_cast()`; the `Ops` group generic.
- The validation layer in the C glue and the shim's `try`/`catch` with
  the abort-callback exception of §13.2; `zulm_engine_error` discards
  the half-built graph.
- Logging through `ggml_log_set()` and `options(zulm.log =)` (§6.8).

**Exit criteria.**
- Every forward operation matches its base-R oracle within f32
  tolerance at random shapes including broadcasts; `zl_rope()` matches
  the split-half and interleaved formulas at full and partial `n_dims`;
  `zl_softmax()` with masks of every broadcast shape the kernel accepts.
- A graph's inputs rewritten a thousand times between runs give the
  same outputs as fresh graphs.
- A deliberately invalid construction raises `zulm_engine_error` on
  Linux and macOS, and the process continues correctly afterwards; the
  Windows outcome is recorded in design §13.2.
- The hostile-input suite for graph construction reaches no assertion.

**Design.** §4, §5.3, §6.1, §6.2, §6.8, §13.2; D6, D10, D30, D37, D38.

**Deviations (2026-10-14).** `zl_gelu()` gained `approximate = c("none",
"tanh")`, defaulting to the exact form, because ggml's tanh form reads
an f16 table (design §5.3). Indices count from 0 and must be graph
inputs, so their range is checked before every run. A deliberately
invalid construction is reached through an internal `unchecked:`
operation prefix that skips validation, since the public functions
validate everything.

## Stage 4 — Autograd, trainer and optimisers

**Issue.** [#6](https://github.com/pedrobtz/zulm/issues/6), sub-issue of
[v0.1.0](https://github.com/pedrobtz/zulm/issues/1).

**Goal.** Graphs with a declared loss train through `ggml-opt` with
AdamW or SGD, gradient accumulation, a per-step learning rate and
global-norm clipping, and every operation with a backward pass has a
gradient check.

**Work.**
- The backward pre-check walking the forward graph and raising
  `zulm_unsupported_backward` for forward-only operations on a gradient
  path, naming the operation and the R call.
- The compositions of §6.3: layer norm as RMS norm of a centred input,
  broadcast subtraction as add of a negation, division by a broadcast
  operand refused until P2 is vendored.
- `zl_adamw()`, `zl_sgd()`, `zl_trainer()` with `accumulate` and
  `clip_norm`, `zl_step()` with `lr`, `zl_grad()`, `zl_reset()`;
  `zulm_nonfinite_warning`.
- P1, P2 and P7 vendored once their behaviour is pinned by tests
  (whether or not upstream has merged them); regression tests for each.

**Exit criteria.**
- Central finite differences in R agree with ggml's gradients for every
  operation and composition with a backward pass, at random shapes
  including broadcasts.
- A step with `clip_norm` scales every gradient by the factor computed
  in R; without P7 vendored, `clip_norm` is `zulm_invalid_argument`
  naming the patch.
- The P1 and P2 assertion cases of design §9.3 train.
- Forward-only operations on a gradient path are refused before ggml
  sees them.

**Design.** §6.2 to §6.4, §9.3; D5, D7, D26.

**Deviations (2026-10-14).** P7 does more than clip: it also makes every
gradient the optimiser step reads contiguous, since a parameter used
through a permutation has a strided gradient that upstream's step would
apply to the wrong elements. `zl_grad()` builds its own backward graph
on a copy of the forward graph, because `ggml-opt` keeps gradients only
inside its private copies. A trained graph holds at most 2048 nodes
between its parameters and its loss (`ggml_opt_init()` builds at
`GGML_DEFAULT_GRAPH_SIZE`). A number divided by a tensor is now
`scale_bias(x, 0, c) / x`, as `ggml_fill` has no backward. A weight
broadcast over the fourth dimension of `zl_crossprod()`'s second operand
has no gradient in ggml and is refused on a gradient path. Valgrind's
runner ran out of memory on the gradient tests: the trainer's scheduler
is now sized for `ggml-opt`'s graphs, and `zl_graph()` and `zl_trainer()`
collect garbage when unreferenced objects hold over 128 MB outside R's
heap (design §6.6); contexts are sized by use, since valgrind pays for
reserved memory. Three crashes that fuzzing found later, in Stage 13 but
in Stage 3's code, are fixed here: ggml's debug `assert()` aborting R on
a NaN in softmax (ggml's sources are now compiled with `NDEBUG`, as
upstream's release builds are), a transposed column reaching kernels
that assert dense rows, and a negative `eps` reaching `rms_norm` from
C. Stage 1 was to
add the vendored copyright holders to `Authors@R`; this stage does, with
`inst/COPYRIGHTS`.

## Stage 5 — zurand in graphs and per-row loss sums

**Issue.** [#7](https://github.com/pedrobtz/zulm/issues/7), sub-issue of
[v0.1.0](https://github.com/pedrobtz/zulm/issues/1).

**Goal.** Every random number zulm draws comes from zurand's C table
under the session key, in and out of graphs, and every reported loss is
a fixed-order sum of per-row values, so that neither depends on the
thread count.

**Work.**
- `zl_seed()` holding an `rng_key` with the `philox4x64` engine; stream
  keys folded in R from names, step keys by `fold_int()` in C; the f32
  rounding rule (uniforms towards zero, normals to nearest).
- `zl_noise_normal()` and `zl_noise_uniform()` as a forward-only custom
  operation split across pool tasks by element; `zl_rng_uniform()` and
  `zl_rng_normal()` in R; `zulm_info()` reporting the key and zurand's
  table version; a load-time check for `ZURAND_API_VERSION >= 3`.
- The per-row loss operation and the pairwise fixed-order `double` sum
  on the main thread; `zl_step()` and `zl_forward()` report through it.

**Exit criteria.**
- In-graph draws equal `zurand::rng_uniform()` and `rng_normal()` on the
  folded keys, rounded by the stated rule, on every CI platform.
- Draws are identical across thread counts and when a batch is split in
  two with matching offsets; uniforms are never 0 or 1 in f32.
- Reported losses are bit-identical at one, two and four threads on a
  cross-entropy graph, where `ggml_cross_entropy_loss`'s own value is
  not.
- A zurand below table version 3 is refused at load with
  `zulm_companion_error`.

**Design.** §7.1, §7.2; D18, D19, D20; open question 9 (not blocking).

## Stage 6 — Modules, the driving model and PyTorch fixtures

**Issue.** [#8](https://github.com/pedrobtz/zulm/issues/8), sub-issue of
[v0.1.0](https://github.com/pedrobtz/zulm/issues/1).

**Goal.** The modules of §5.2 exist, the §1.1 model trains end to end on
synthetic data to the acceptance target, and PyTorch fixtures pin the
transformer block, AdaLN, the losses and the two §1.2 inference blocks.

**Work.**
- `zl_linear()`, `zl_embedding()`, `zl_norm()`, `zl_attention()`,
  `zl_mlp()`, `zl_block()`, `zl_adaln()`, `zl_time_embedding()`.
- `tools/make-torch-reference.py` writing GGUF fixtures (weights,
  inputs, outputs, gradients) under 1 MB for the block, AdaLN, the
  losses, a TimesFM-style attention block (split-half rotary, query and
  key normalisation, per-dimension scale, `scale = 1`, prefix mask) and
  a Toto-style block (interleaved partial rotation, xPos factors,
  `scale = 1 / d`, unit-scaled linears).
- The §1.1 model as a CI-only acceptance test: width 64, four heads, one
  block, four-class kind head, flow head over seven targets, 1 000
  AdamW steps on the synthetic marked process; Euler sampling of the
  head on a forward-only graph.

**Exit criteria.**
- Design §15 criterion 2: mean loss of steps 901–1 000 below 60 % of
  steps 1–100; parameters and reported losses bit-identical at one and
  two threads; Euler sampling returns finite values.
- Every fixture reproduces PyTorch's outputs and gradients within
  tolerance, loaded from GGUF with `zl_load()`.
- Each module matches a hand-written R version.

**Design.** §1.1, §1.2, §5.2, §11 (fixtures), §15 criteria 2, 3 and 9.

**Deviations (2026-10-14).** The synthetic marked process first gave the
model too little signal: the last 100 steps' mean loss was 67 % of the
first 100's. Its kind means were tripled and its noise cut to 0.1, which
gives 18 %; the criterion itself is unchanged. Constants and `repeat`
were added to graphs, which the modules need (each constant has a
buffer of its own). The acceptance test runs in an `acceptance`
workflow, which sets `ZULM_ACCEPTANCE=true`.

## Stage 7 — Thread pool, interrupts, fork and determinism

**Issue.** [#9](https://github.com/pedrobtz/zulm/issues/9), sub-issue of
[v0.1.0](https://github.com/pedrobtz/zulm/issues/1).

**Goal.** zulm owns one persistent thread pool, is interruptible between
graph nodes, survives a fork, and meets its determinism contract under
test.

**Work.**
- `zl_threads()` with the core cap and the `_R_CHECK_LIMIT_CORES_` cap;
  the persistent `ggml_threadpool`, recreated on resize; the polling
  measurement (0 against ggml's 50) recorded in design §6.7.
- The abort callback as interrupt check with `R_ToplevelExec()`;
  `zulm_interrupt`; the documented undefined optimiser state after an
  interrupted step.
- Fork safety: the pool abandoned and recreated in a child.
- The determinism suite: same seed twice; parameters and losses at one,
  two and four threads after 200 steps of the §1.1 model with and
  without `clip_norm`; forward outputs of the §1.2 blocks at one, two
  and four threads; each ISA variant forced on hardware that has it.

**Exit criteria.**
- An interrupt during a long graph returns to R with `zulm_interrupt`
  and the session is usable afterwards.
- A forked child trains with two threads on every POSIX leg.
- Every determinism test passes; the polling decision and the
  oversubscription measurement are in design §6.7.

**Design.** §6.5, §6.7; D11, D12.

**Deviations (2026-10-14).** zulm keeps a registry of its CPU backends and
detaches the pool from every one before freeing it, since
`ggml_backend_cpu_set_threadpool()` pauses the previous pool and freeing
it first crashed the next computation. The fork test uses `parallel`,
added to `Suggests`. The oversubscription measurement is the drafting
session's, already in §6.7.

## Stage 8 — safetensors and weight types

**Issue.** [#10](https://github.com/pedrobtz/zulm/issues/10), sub-issue of
[v0.1.0](https://github.com/pedrobtz/zulm/issues/1).

**Goal.** Hub checkpoints load into a store without conversion, and f16
and bf16 weights can stay in memory with their precision cost measured
and documented.

**Work.**
- `zl_safetensors_read()`, `zl_load_safetensors()` with a name map,
  `zl_save_safetensors()`: length and header read in C, header parsed
  and validated through `zujson` in R, buffer read in C straight into
  the store; the checks of §7.4; `zulm_file_error`.
- `zl_param(type = "f16" | "bf16")` filled without widening by
  `zl_load()` and `zl_load_safetensors()`; `ggml_mul_mat` on such
  weights; `zulm_info()` and `zl_param_names()` reporting types.
- The precision test: f16 and bf16 against f32 within the tolerance
  §6.9 states, and failing if the difference falls below it, so the
  documentation stays true.
- `tools/make-torch-reference.py` writing a safetensors copy of each
  fixture; a fixture header from a real Hub checkpoint (Toto 2.0 4M, 48
  tensors, no data); a fuzz target for headers under the r-actions
  harness.

**Exit criteria.**
- Round trips at f32, f16 and bf16; files written by the Python
  `safetensors` package load with the documented layout rule
  (`[out, in]` becomes `c(in, out)` with no transposition).
- The Toto header parses and validates; malformed headers are
  `zulm_file_error`; the fuzz target runs clean.
- Design §15 criterion 11's f16 clause holds.

**Design.** §6.9 (weight types), §7.4; D13, D22, D35, D36.

**Deviations (2026-10-14).** The libFuzzer target for headers is Stage
13's, with the other fuzz targets under one harness; this stage has a
mutation test that corrupts a valid header byte by byte and expects a
`zulm_file_error` or a clean load every time. Two arguments were added:
`zl_load(keep_types = TRUE)` keeps a GGUF file's f16 and bf16 tensors in
their type (by default it still widens, as §6.1 says), and
`zl_param_names(p, types = TRUE)` reports types; `zulm_info()` reports
the build, not a store. Measured precision bands: f16 within 2e-4 to
5e-3 of the output's scale, bf16 within 5e-4 to 1e-2.

## Stage 9 — State tensors and the graph cache

**Issue.** [#11](https://github.com/pedrobtz/zulm/issues/11), sub-issue of
[v0.1.0](https://github.com/pedrobtz/zulm/issues/1).

**Goal.** Graphs can read and write persistent state tensors, which give
a key-value cache for incremental decoding and a sliding window without
rebuilding graphs, and a decode loop whose shapes vary builds each shape
once.

**Work.**
- `zl_state()`, `zl_state_get()`, `zl_state_set()` with `offset`,
  `zl_state_write()` emitting `ggml_set_rows` with the node flagged as
  an output; state excluded from `zl_save()` and from training.
- The C side of `input_write_f32_at()` and `state_write_f32_at()`
  (registered in the table in Stage 12).
- `zl_graph_cache()` keyed by input shapes, least-recently-used eviction
  under `getOption("zulm.max_bytes")`.
- The TimesFM-style decode test: an encode graph for the context and a
  decode graph per block writing keys and values into fixed-capacity
  state under a mask, against one full-context forward pass.

**Exit criteria.**
- A decode of 256 values through state tensors equals the full-context
  forward pass within f32 tolerance, for several `n_new` and fill
  levels (design §15 criterion 11).
- Offset writes from R and C land where documented; out-of-range
  offsets are errors.
- `zl_graph_cache()` builds once per shape and evicts under the cap;
  graph construction for a twenty-block model is under 5 ms per shape.

**Design.** §6.9 (state tensors, fixed capacity, graph cache); D34;
open question 17.

**Deviations (2026-10-14).** Graph construction for a twenty-block model
(980 nodes) takes about 21 ms per shape on an Apple M2, not under 5 ms:
the time is R's, about 20 µs per operation across the closures that check
and wrap each one, against 2.5 µs in C. Building a single-tensor lookup
for `zl_param_tensor()` and a quiet call path for graph building brought
it down from 30 ms; going further would mean building modules in C. The
cache pays it once per shape, so a decode loop over ten block sizes
spends about 0.2 s building. The acceptance workflow keeps it under
50 ms. States are read inside `build()` through `zl_param_tensor()`,
which takes a state's name as well as a parameter's, so no
`zl_state_tensor()` is added; a graph that writes a state cannot be
trained (`zl_trainer()` refuses it). `zl_graph_cache()` treats an input
given as an R integer vector as an i32 input. `input_write_f32_at()`
and the state members exist in C and are tested through internal entry
points until Stage 12 registers them.

## Stage 10 — Flash attention

**Issue.** [#12](https://github.com/pedrobtz/zulm/issues/12), sub-issue of
[v0.1.0](https://github.com/pedrobtz/zulm/issues/1).

**Goal.** `zl_flash_attention()` runs upstream's forward-only flash
attention with the mask format it requires, agrees with the plain form,
and its thread behaviour is measured and recorded.

**Work.**
- `zl_flash_attention()` over `ggml_flash_attn_ext`: the layouts of
  §6.9, the mask converted to f16 and padded as the kernel requires;
  refused on a gradient path.
- Agreement tests against the plain form within f32 tolerance at
  several shapes, including a 10 240-position context on CI.
- The thread-count measurement; the result written into design §6.5 and
  §6.9, and the decision whether it is enabled by default or shipped
  disabled with the plain form as the reference (open question 16).

**Exit criteria.**
- Agreement with the plain form within f32 tolerance at every tested
  shape.
- Thread-count behaviour measured at one, two and four threads and
  recorded in the design, with the default decided.
- A 10 240-position forward pass runs within the memory cap.

**Design.** §6.9 (flash attention); open questions 8 and 16.

**Deviations (2026-10-14).** The kernel in v0.26.0 does not require the
mask to be padded, so none is; it does split a single query's keys
across threads, so `zl_flash_attention()` computes a single query as two
identical ones and is thread-invariant everywhere, which answers open
question 16 with "enabled by default". The 10 240-position test runs in
the acceptance workflow, under a 64 MB cap, rather than in every check
leg, since sanitizers and valgrind would take minutes over it.

## Stage 11 — Arrow batches

**Issue.** [#13](https://github.com/pedrobtz/zulm/issues/13), sub-issue of
[v0.1.0](https://github.com/pedrobtz/zulm/issues/1).

**Goal.** Training batches come straight from Arrow streams (DuckDB,
Parquet, `arrow`) through `nanoarrow`, with one copy and the type, null
and chunk rules of design §7.3.

**Work.**
- The Arrow C data interface definitions vendored (Apache-2.0 notice in
  `inst/COPYRIGHTS`); `nanoarrow` in `Suggests`.
- `zl_arrow_batches()` and `zl_next()`: the type map, `na = "error"` and
  `"mask"`, chunk accumulation to exactly `rows`, `last = "drop"` and
  `"pad"`, dictionary codes; `zulm_arrow_error` with column and row;
  stream read and released on the main thread only.
- `batch_fill` in C (registered in Stage 12); `zl_step()` and
  `zl_forward()` accepting an iterator as `data`.
- Fixtures: nanoarrow streams, a DuckDB table and a Parquet file, with
  record batches smaller than, equal to and larger than `rows`.

**Exit criteria.**
- The §1.1 model trained from a DuckDB table through an Arrow stream
  gives results identical to training from the same rows as R arrays
  (design §15 criterion 12).
- Every supported type, both null policies, dictionaries that change
  between chunks, and the release callbacks called exactly once are
  tested.
- The suite passes with `nanoarrow` absent, skipping the Arrow tests
  and giving `zulm_companion_error` where documented.

**Design.** §7.3; D17, D21; open question 14.

**Deviations (2026-10-14).** The DuckDB and Parquet fixtures run as
`tools/acceptance/arrow-duckdb.R` in the acceptance workflow, not as
package tests: `duckdb` in `Suggests` would be built from source,
instrumented, in the sanitizer images. The Parquet file is written by
DuckDB at run time rather than committed. The package tests use
nanoarrow streams and a counting stream in C, which also runs without
nanoarrow. `map` marks integer inputs with `zl_int()` around column
names, which the design left open. A dictionary that changes between
record batches is an error; levels given up front are not offered.
Dictionary codes may be unsigned, as DuckDB's are. The R CMD check
caller now runs r-actions' `nosuggests` leg, and the acceptance workflow
a job without nanoarrow.

## Stage 12 — The C table and the zutsfm proof

**Issue.** [#14](https://github.com/pedrobtz/zulm/issues/14), sub-issue of
[v0.1.0](https://github.com/pedrobtz/zulm/issues/1).

**Goal.** Other packages drive zulm from C through a versioned table of
opaque handles, and both consumers are shown to build on it: a fixture
consumer for zuflow's pattern, and zutsfm's Toto 2.0 4M running on
zulm with its parity fixtures green.

**Work.**
- `inst/include/zulm.h` with every member of design §8, registered as
  `zulm_api_v1`; `zulm_api_get()`; return codes and `message()`;
  `rng_stream()` and the name-based draw members; the state and offset
  members; `batch_fill`.
- A fixture consumer package under `tests/testthat/` that builds
  against the header: a sampler loop over `compute`,
  `input_write_f32`, `output_read_f32` and `rng_normal_f32`; weight
  averaging through `param_read_f32` and `param_write_f32`; a state
  write; `batch_fill`; `struct_size` and version checks; a standalone
  compile of the header as C99 and C++17.
- A branch of `pedrobtz/zutsfm` in which the Toto 2.0 4M port's tensor
  runtime is zulm, run in zutsfm's CI against zulm's `main`; the
  branch link recorded in design §15 and in `cran-comments.md` as a
  reverse-dependency check.

**Exit criteria.**
- The fixture consumer passes under r-actions on every leg (skipped on
  CRAN as the family's C-table tests are).
- zutsfm's committed parity fixtures for Toto 2.0 4M pass with zulm as
  the runtime, within zutsfm's documented tolerance, on CPU, on every
  CI leg (design §15 criterion 10).
- A consumer compiled against a shorter table version is refused with a
  clear message.

**Design.** §7.8, §7.9, §8; D8, D25, D33; the §15 criteria 7 and 10.

**Deviations (2026-10-15).** "A consumer compiled against a shorter
table version is refused" is read with §8's append-only rule: the
header's `zulm_api_get()` refuses an installed table shorter than the
header the consumer was built against, and a consumer built against an
older, shorter header keeps working. `zulm.h` names the return codes
(`ZULM_E*`), the element types (`ZULM_TYPE_*`) and `ZULM_END`, which
`batch_fill` returns at the end of the stream; an Arrow error there is
`ZULM_EFAILED` with its message. `ggml_version()` lists every vendored
patch, as `"0.26.0+p1,p2,p7,p8,p9,p10"`. The table has no output-shape
member: a consumer knows the shapes of the graph it built in R. The
zutsfm branch, `zulm-runtime`, drives zulm from R, as §7.9 expects of a
first port; it uses nothing from the table.

## Stage 13 — Fuzzing, benchmarks and documentation

**Issue.** [#15](https://github.com/pedrobtz/zulm/issues/15), sub-issue of
[v0.1.0](https://github.com/pedrobtz/zulm/issues/1).

**Goal.** The package is fuzzed, measured against its targets, and
documented for users and for the two consumers.

**Work.**
- Fuzz targets under the r-actions harness: graph construction with
  random operation sequences and shapes, the safetensors header (from
  Stage 8), the Arrow type map.
- `tools/run-benchmarks` measuring the §12 training targets (512³
  product, the §1.1 step at one and two threads, R overhead) and
  inference targets (the TimesFM block, Toto 2.0 4M on 4 096 values, a
  decode step, the native hook's row), recorded in design §12.
- pkgdown reference for every exported function; vignettes: training
  the §1.1 model from synthetic data, and running a pretrained block
  from safetensors with state tensors; `README.md` with the native
  build section as zufft's; `NEWS.md` under the development heading.
- `cran-comments.md` drafted: the r-actions legs as test environments,
  the `abort` symbol if it remains, the reverse-dependency check on the
  zutsfm branch.

**Exit criteria.**
- Every fuzz target runs clean under ASan and UBSan for the configured
  time.
- Every §12 target is met, or the miss is recorded in the design with
  the measurement.
- Every exported function has a reference page; both vignettes build on
  CI in under ten minutes; coverage is reported.

**Design.** §11, §12, §15 criteria 4 and 6.

**Deviations (2026-10-15).** `zufuzz` is a skeleton, so the fuzz
targets run under r-actions' libFuzzer harness with R embedded
(`tools/fuzz/`, the `fuzz` workflow): a minute a target on a pull
request or a push, an hour in the full run before submission. They drive zulm through its R functions, so
the header target fuzzes zulm's C readers (GGUF and the safetensors
header length) while the safetensors header's checks, which are R and
`zujson`, keep Stage 8's mutation test. The first runs found fifteen
bugs, fixed in this stage and pinned in `test-fuzz-findings.R`; two
were in ggml (patch P11, and P7's clipping). Three §12 targets are
missed and recorded in the design with their measurements: the §1.1
step (36.7 ms against 35), a decode step (1.38× against 1.2×) and
graph construction (31 ms against 5). The second vignette runs an
attention block from the test fixtures, shipped in `inst/extdata`, as
the "pretrained block".

## Stage 14 — v0.1.0 readiness

**Issue.** [#16](https://github.com/pedrobtz/zulm/issues/16), sub-issue of
[v0.1.0](https://github.com/pedrobtz/zulm/issues/1).

**Goal.** Only the submission itself is left.

**Work.**
- `Version: 0.1.0` and the matching `NEWS.md` heading.
- `Remotes:` removed: zurand and zujson are on CRAN (zurand's own
  submission precedes this stage).
- `cran-comments.md` final, listing the r-actions CI legs as test
  environments.
- The `pkg-cran-review` skill run, every finding resolved.
- `urlchecker::url_check()` and `spelling::spell_check_package()` clean.
- A full-profile r-actions run green on the release commit: every workflow
  dispatched with `full: true`, or the readiness pull request labelled
  `full-ci` (CLAUDE.md, "Quick checks, a full run before submission").

**Exit criteria.**
- All of the above hold on the release commit.
- Every design §15 criterion for v0.1.0 is met and referenced from a
  test or a CI job.

**Design.** §15.

**Deviation (2026-12-04).** Merged in
[#36](https://github.com/pedrobtz/zulm/pull/36) with the version set,
`cran-comments.md` and the spelling wordlist written, and the
patches' upstream issues linked. Three items could not hold yet:
`Remotes:` stays because `zurand` is not on CRAN, the final full run
waits for the release commit, and `pkg-cran-review` waits for the code
that is submitted. The re-plan moves them to Stages 19 and 20.

## Stage 15 — ggml v1.2.0

**Issue.** [#44](https://github.com/pedrobtz/zulm/issues/44), sub-issue of
[v0.1.0](https://github.com/pedrobtz/zulm/issues/1).

**CI.** `full — vendored library updated`: sanitizers, valgrind, rchk
and every variant on every platform leg see the new upstream code, and
Stage 16 patches the same tree.

**Goal.** zulm bundles ggml `v1.2.0` with four patches (P2, P7, P8,
P10), and `tanh` and `concat` are trainable.

**Work.**
- Retarget the draft [#43](https://github.com/pedrobtz/zulm/pull/43)
  (`v1.0.0`) to `v1.2.0`, keeping its work: `patch -N` in
  `tools/vendor-ggml`, P10 rebased, `zl_causal_mask()` through `TRI`,
  `ADD1` and `DIAG_MASK` out of the backward tables.
- Drop P9 and P11 as well as P1. Upstream reads both GGUF types into an
  `int32_t` (design §9.3, re-plan status).
- `GGML_UNARY_OP_TANH` into `unary_has_backward()` and `GGML_OP_CONCAT`
  into the backward pre-check (`src/zlm_train.c`), with the
  validation `concat` needs on a gradient path.
- `tools/gen-build` re-run; `tools/patches/README.md`, design §9 and
  every `v0.26.0` reference in the design, `README.md`, `NEWS.md` and
  `CLAUDE.md` updated; `zulm_info()` reports the new tag.
- `tools/bench-variants.R` and the §12 benchmarks re-run on the
  release build. A target that moves by more than 10% is recorded in
  design §12.

**Tests.**
- Patch set: `zulm_info()$ggml_patches` is exactly P2, P7, P8 and P10,
  and `src/ggml/VERSION` names `v1.2.0`, in `test-vendor.R`.
- Malformed GGUF files: the P9 and P11 fuzz findings are still refused
  with their condition class, and UBSan in the full run reports nothing
  on upstream's code, in `test-fuzz-findings.R`.
- `tanh` gradient: central finite differences, in `test-grad.R`.
- `concat` gradient, along each of the four dimensions and with
  operands of unequal length: central finite differences, in
  `test-grad.R`.
- Causal mask: forward against the base-R lower triangle, and its
  gradient against finite differences, in `test-ops.R` and
  `test-grad.R`.
- Everything already pinned stays bit for bit: the PyTorch fixtures
  (`test-fixtures.R`), the thread-count invariance tests
  (`test-threads.R`) and the zutsfm parity fixture (`test-c-table.R`).
  If a kernel change moves a fixture, the change is recorded with the
  new tolerance, not hidden.

**Exit criteria.**
- `tools/vendor-ggml --verify` and `tools/verify-ggml` pass, and the
  `vendor` and `build-flags` workflows are green.
- Every **Tests.** line holds, and the new gradient tests were seen to
  fail before their rule was added.
- A full-profile run (`full-ci`) is green on the pull request.

**Design.** §9, §9.3, §5.3, D43.

**Notes (2026-12-04).** No exit criterion moved. `concat` trains when
its gradient arrives with dense rows; through `zl_t()` it is refused
with `zulm_unsupported_backward`, since upstream's backward views the
gradient with the element size as its first stride and ggml asserts
(design §5.3). Upstream also gained a `SIGMOID` backward by `v1.1.1`;
this stage does not enable it, as it asks only for `tanh` and
`concat`. The P9 and P11 regression tests moved from `test-persist.R`
to `test-fuzz-findings.R`, where this stage's Tests line puts them.

## Stage 16 — Optimiser state and exact resumption

**Issue.** [#45](https://github.com/pedrobtz/zulm/issues/45), sub-issue of
[v0.1.0](https://github.com/pedrobtz/zulm/issues/1).

**CI.** `full — a new vendored patch and a new file written and read
by C`: ASan, valgrind, the fuzz targets with the new file, and a
dispatched step-20 gctorture run.

**Goal.** A trainer can be saved and restored, and training resumed
this way equals uninterrupted training bit for bit.

**Work.**
- Patch P12 (`tools/patches/p12-opt-state-accessors.patch`):
  `ggml_opt_grad_m()`, `ggml_opt_grad_v()`, `ggml_opt_iter()` and
  `ggml_opt_set_iter()`. Open the upstream issue (P12 is a feature, as
  P7 is) and link it from the patch header and the README.
- `zl_trainer_save(tr, path)` and `zl_trainer_load(tr, path)`, as
  design §6.6 describes, through the GGUF writer and reader that
  `zl_save()` and `zl_load()` use. Both are refused without P12.
- Each refusal with its class: names, shapes, optimiser type or
  `accumulate` that differ from the trainer's; a save in the middle of
  an accumulation period; a trainer from another variant
  (`zulm_stale_error`).
- The trainer-state file joins the file fuzz target's seeds
  (`tools/fuzz/seeds`).
- `zl_reset()` documented beside the new functions. The
  "fresh optimiser state" caveat leaves `zl_save()`'s page.
- `NEWS.md` entry and a section in the training vignette.

**Tests.**
- Exact resumption (§15 criterion 13): the §1.1 model for 200 steps
  against 80 steps, then save, load into a new trainer and 120 more
  steps. Parameters and every loss are `identical()`, at one thread and
  at two, under AdamW and under SGD, with `accumulate = 1` and `4`. In
  `test-train.R`; the full-size run is in `test-acceptance.R`.
- Against `zl_save()` alone: resuming from a store without the state
  gives different parameters after one step, so the test above can
  fail. In `test-train.R`.
- Round trip: save, load and save again give identical bytes. In
  `test-persist.R`.
- Each refusal above, by condition class. In `test-train.R`.
- A truncated or corrupted file is refused with a class and leaves the
  trainer as it was: its next step equals that of a trainer that never
  tried the load. In `test-hostile.R`.
- Moments read through P12 match an R AdamW oracle for three steps on
  a two-parameter model, in `test-train.R`.

**Exit criteria.**
- Every **Tests.** line holds and was seen to fail.
- The fuzz targets run clean with the new seeds, and the smoke set is
  regenerated (`Rscript tools/smoke-tests.R`) for the new C entry
  points.
- A full-profile run is green on the pull request, and so is a
  dispatched step-20 gctorture run on its last commit.

**Design.** §6.6, §9.3 (P12), §15 criterion 13, D42.

**Deviation (2026-12-05).** The exact-resumption grid runs at one thread
in `test-train.R` and at two in `test-acceptance.R` (the `acceptance`
workflow), with the full-size run. At two threads in `test-train.R` it
took the `valgrind` job past its 300-minute limit: valgrind runs the
pool's threads one at a time, so each of the graph's per-node barriers
waits out a time slice, and 1 600 steps of the §1.1 model hold hundreds
of thousands of them. The tests are otherwise as listed.

## Stage 17 — Assurance

**Issue.** [#46](https://github.com/pedrobtz/zulm/issues/46), sub-issue of
[v0.1.0](https://github.com/pedrobtz/zulm/issues/1).

**CI.** `quick`.

**Goal.** `.agents/assurance.md` exists and is filled. Every check the
shared assurance rules require for zulm's kinds is wired. Every gap is
an issue.

**Work.**
- Write `.agents/assurance.md` with the `pkg-assurance` skill, from the
  template. List zulm's boundaries (GGUF, safetensors, Arrow, the C
  table), its long-lived objects (stores, graphs, trainers, state
  tensors, the graph cache, variants) and its limits. Each row names
  the test that is its oracle.
- Call `assurance.yml` with `ungated-jobs: fail`, and gate
  `acceptance`, `build-flags`, `interop` and `portability` through
  `changes.yml` ([#38](https://github.com/pedrobtz/zulm/issues/38)).
- Wire the checks the kinds require that are not running yet
  (`alloc-failure`; `mutation` on the C core; `fuzz` with a
  `reach-floor`), and read their first results.
- File a `gap` issue for each row with no oracle, each mutation
  survivor that shows a missing check, and each fuzz-reach or native
  coverage gap.

**Tests.**
- Each row of `.agents/assurance.md` names an existing test file and
  test, checked by `assurance.yml`.

**Exit criteria.**
- `assurance.yml` green with `ungated-jobs: fail`; #38 closed.
- Every `gap #<n>` is closed, or moved under "After 0.1.0" with a
  reason.

**Design.** §11.

**As done (2026-12-05).** `.agents/assurance.md` declares all five
kinds and holds 17 boundary, 9 object and 16 limit rows. `assurance.yml`
runs with `ungated-jobs: fail`, and `acceptance`, `build-flags`,
`interop` and `portability` are gated through `changes.yml` (#38). The
gaps the audit found and closed here: the memory cap straddled on every
path, where `zl_param()`'s check in R now counts a tensor as the store
does (data and 64 bytes); parameter names at 63 and 64 bytes; the
thread cap; the graph cache's cap; a store and a graph from another
variant; an iterator and a graph cache restored from `saveRDS()`;
objects made before a fork; the view-offset refusal (#52); and the
safetensors and trainer-state files zulm writes, read by the
`safetensors` and `gguf` Python packages in `interop`. The fuzz
`reach-floor`s are 38% (graph), 30% (files) and 8% (arrow) of the
lines, a little under the quick run's 41.3%, 32.6% and 9.4%. Deviations:
- `alloc-failure` runs in the full profile only (dispatch or
  `full-ci`), not on every pull request: it installs every variant with
  one compiler process, about four minutes, before it sweeps, which the
  quick profile's five minutes cannot hold. Its first sweep, run
  locally with the workflow's interposer, found the process killed on
  many paths (#55). That is a bug, for Stage 18.
- `mutation` is not wired: Mull needs a C test binary, and zulm tests
  its C only inside R (#57, after 0.1.0).
- #56, a training graph past `GGML_DEFAULT_GRAPH_SIZE`, reached a ggml
  assertion; at 2049 nodes and leaves its first step aborted the
  process. It is fixed here rather than in Stage 18: `zl_trainer()`
  counts `ggml-opt`'s graphs on a copy and refuses with
  `zulm_invalid_argument`, the maintainer's decision, recorded in design
  §6.2.
- **Deviation (2026-12-05).** Quick-profile checks over five minutes on
  this pull request: R-CMD-check ubuntu-latest (release) 7m43s to 9m04s,
  clang23 6m12s to 7m01s, build-flags macos-15-intel 5m06s to 6m03s,
  gctorture 5m01s to 5m46s, pkgdown 5m23s and rchk 5m01s. Tuning them
  is left to Stage 18.

## Stage 18 — Full CI

**Issue.** [#47](https://github.com/pedrobtz/zulm/issues/47), sub-issue of
[v0.1.0](https://github.com/pedrobtz/zulm/issues/1).

**CI.** `full — closing stage`.

**Goal.** The full r-actions profile is green on the code that will be
submitted.

**Work.**
- Run the full profile (`full-ci`) and fix what it finds: valgrind,
  ASan and UBSan, every platform leg, `nosuggests`, `nold`,
  cran-special, rchk, the analyzers, an hour of fuzzing per target, and
  coverage.
- Dispatch gctorture at step 20 on the branch and fix what it finds,
  together with any open `gctorture` issue.
- The repository is private now, so Actions minutes count. Run the full
  profile once, fix everything, and run it again, rather than once per
  fix.

**Tests.**
- Each finding gets a regression test in the file of the code it
  fixes, seen to fail before the fix.

**Exit criteria.**
- A full-profile run is green on the pull request, and a dispatched one
  is green on the merge commit.
- A dispatched step-20 gctorture run is green on the pull request's
  last commit.

**Design.** §11, §13.

**As done (2026-12-05).** The full profile dispatched on main (3c8fa20)
was green except `alloc-failure`, which found #55, and `measure`'s
`targets` job. #55 is fixed as design §13.2 records: allocating ggml
calls run under the guard, every glue allocation is checked, a failed
one is `zulm_memory_error` and the session goes on, and `zulm_info()`
reads its build record once, when the variant loads. The tests sweep
the store, graph, trainer, GGUF and safetensors paths with a hook that
fails the n-th allocation; on Windows they found `ggml_fopen()`, whose
path conversion aborts when its allocation fails, so the glue opens files
under the guard too. `alloc-failure` requires each phase's count of
`zulm_memory_error` runs from its first green sweep: 15 (store), 59
(graph), 173 (train) and 301 (files). The quick profile builds with `MAKEFLAGS=-j4`
in R-CMD-check, gctorture and pkgdown. Deviations:
- `measure`'s Toto row is best-effort. It needs `zutsfm`, a private
  repository the job's token cannot read; the job installs it with
  `continue-on-error` and skips the row without it.
- The in-suite allocation sweeps skip under valgrind (`VALGRIND_OPTS`):
  a backend abandoned after a failed computation is leaked on purpose,
  and valgrind fails on any definite leak.

## Stage 19 — v0.1.0 readiness, again

**Issue.** [#48](https://github.com/pedrobtz/zulm/issues/48), sub-issue of
[v0.1.0](https://github.com/pedrobtz/zulm/issues/1).

**CI.** `full — closing stage`.

**Goal.** Everything for the submission is in place except the review.

**Work.**
- `Remotes:` removed, which needs `zurand` on CRAN.
- `NEWS.md` under `# zulm 0.1.0` covers Stages 15 and 16: the bundled
  `v1.2.0`, trainable `tanh` and `concat`, and the trainer state
  functions. `Version: 0.1.0` stays.
- `cran-comments.md` updated: the r-actions legs as test environments.
- `urlchecker::url_check()` and `spelling::spell_check_package()`
  clean.
- Every design §15 criterion, 13 included, referenced from a test or a
  CI job.

**Tests.**
- None new; the criteria map to existing tests.

**Exit criteria.**
- All of the above hold, and a full-profile run is green on the merge
  commit.

**Design.** §15.

**Deviation (2026-12-18): CRAN deferred 2026-12-18; r-universe first.**
The maintainer made CRAN submission optional and deferred it: zulm's
first release goes to r-universe from `main`. So `Version: 0.1.0` and
the `# zulm 0.1.0` heading are set here, with no tag and no GitHub
release, and the CRAN-only items do not hold:
- `Remotes: pedrobtz/zurand` stays. zurand is not on CRAN, and
  r-universe resolves it from GitHub.
- `cran-comments.md` stays as #113 left it, accurate but with no
  `## Submission` section and no answer to CRAN's note about a
  dependency outside the mainstream repositories. Both wait for the
  submission.
- `pkg-cran-review` does not run again here (Stage 20's deviation).
  It runs before a CRAN submission, when one is decided.

The rest holds: `NEWS.md` covers Stages 15 and 16, the README installs
from r-universe, `urlchecker::url_check()` and
`spelling::spell_check_package()` are clean, and design §15's status
table names the test or CI job behind every criterion, 13 included.

## Stage 20 — Review

**Issue.** [#49](https://github.com/pedrobtz/zulm/issues/49), sub-issue of
[v0.1.0](https://github.com/pedrobtz/zulm/issues/1).

**CI.** `full — closing stage`.

**Goal.** The release candidate has been reviewed twice, and only the
submission is left.

**Work.**
1. **Critical review**: the `pkg-critical-review` skill (code, tests
   and style). Its blocking and required findings become sub-issues of
   this stage's issue, fixed together in one pull request.
2. **CRAN review**: the `pkg-cran-review` skill, after those fixes,
   every FAIL and WARN resolved.

**Tests.**
- Each fixed finding has a regression test, seen to fail.

**Exit criteria.**
- Every blocking and required review issue closed, the
  `pkg-cran-review` table clean, and `NEWS.md` reflecting any
  user-visible fix.
- A full-profile run is green on the default branch. Its head becomes
  the release commit.
- No pull request closes this issue: the review skills close it when
  both reviews are done.

**Deviation (2026-12-05).** Stage 20 runs before Stage 19, which stays
open until `zurand` is on CRAN: the maintainer chose to review first, so
zulm can go to r-universe after the review. Stage 19's changes (the
`Remotes:` field removed, `NEWS.md` and `cran-comments.md`, URLs and
spelling) come after this review, and `pkg-cran-review` runs again then.
The critical review of 724a0a3 filed #67 to #110; its blocking and
required findings are sub-issues of #49, fixed in #111 except #83,
which waits on the maintainer.

**Design.** §15.

## After 0.1.0

- **0.2:** the `zuexact` lookup for exactly summed losses (design §7.1);
  forward-only FFT through `zufft` and differentiable DFT spectra with
  patch P6 upstream (§7.5); `argsort` and `top_k` if a consumer asks.
  Neither consumer's first release needs them. `zuexact` and `zufft`
  are on CRAN since this was written, so the reason is scope, not a
  missing dependency.
- zutsfm's asks from its Stage 11: a function that rounds R doubles to
  single precision, and exact comparison for synthetic parity
  fixtures. They are taken when zutsfm files them.
- Graph construction against its 5 ms target (measured 21 to 31 ms,
  design §12), if zutsfm's TimesFM port (its Stage 10) finds the
  first-call cost too high.
- Adopting zurand's `fold_bytes()` and f32 fills if zurand#63 and
  zurand#64 land, with a test that the bits are unchanged (§7.2).
- GPU backends as opt-in `configure` switches, Vulkan then Metal (§17
  question 5); until then zutsfm's `device` is the CPU.
- Quantised weights, mixed-precision training, flash attention in
  training graphs, custom operations through the table, special
  functions through `zuspecial` (§2, Later).
- Assurance gaps of Stage 17, each a test that knows the answer where
  today's checks know less (2026-12-05):
  - mutation testing (#57): Mull needs a C test binary that embeds R
    and runs the suite, which no stage plans;
  - value oracles in the fuzz targets (#58): each needs an hour-long
    run to settle, and the suite already compares every operation, file
    format and stream with an oracle;
  - the 100 MiB safetensors header cap (#59): a straddle writes 200 MiB
    of files, and the cap only bounds one allocation sized from the
    file;
  - the 64 KiB log buffer (#60): it carries diagnostics only, and the
    test needs a C entry point of its own;
  - Arrow releases when `zl_next()` fails mid-stream (#61): the error
    path keeps the batch where the finalizer releases it, and the test
    needs the C test stream to fail on purpose.

## Open questions

- **Stage 1** is the go/no-go of design §13.1: if the variant scheme or
  the clang route fails CRAN's checks, the fallback (`sse42` as the
  x86-64 baseline) changes §13.1 before Stage 2 begins. Open question 7
  (a fourth `avx512` variant; llamafile kernels or the unrolling pragma)
  is decided from Stage 1's measurements.
- **Stage 1** also decides whether `SystemRequirements: GNU make` is
  needed, and whether the native hook can be offered on Windows.
- **Stage 10** decides open question 16, whether flash attention is
  thread-invariant, and so whether it is on by default.
- **Stage 12** depends on zutsfm's maintainer accepting a branch that
  swaps Toto's runtime; the order of the other two ports is zutsfm's
  roadmap decision (design §18).
- **Stage 19** cannot close before `zurand` is on CRAN (`zujson` is).
  Stages 15 to 18 do not wait for it.
- **Stage 16** does not wait for upstream to take P12. It is vendored
  with its issue, as P7 is.
- Open question 9 (zurand#63, zurand#64) blocks nothing: Stage 5 ships
  with zulm's own folding and rounding.
