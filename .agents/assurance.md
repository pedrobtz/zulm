# Assurance

How this package meets the shared `assurance.md` rules. CI checks this
file (r-actions `assurance.yml`), so keep the headings and table
columns as they are.

- **Statuses:** a cell is a fact, `gap #<issue>` or `n/a: <reason>`.
- **Tests:** a cell names a test file and the `test_that()` description
  in quotes, or a workflow and the script it runs.
- Written in Stage 17 (#46), 2026-12-05.

## Kinds

`compiled` `untrusted-input` `spec` `lifecycle` `emits`

Evidence, in plain text because every code span here is read as a kind:

- compiled: src/, the C glue and the vendored CPU subset of ggml.
- untrusted-input: zl_load() and zl_trainer_load() read GGUF files,
  zl_safetensors_read() and zl_load_safetensors() read safetensors files,
  and zl_arrow_batches() reads Arrow C streams from any producer.
- spec: GGUF, safetensors, the Arrow C data and stream interfaces, and the
  operations, gradients and optimisers of design §5 and §6.
- lifecycle: stores, graphs, trainers, graph caches and Arrow iterators are
  external pointers or environments that outlive the call.
- emits: zl_save() and zl_trainer_save() write GGUF, zl_save_safetensors()
  writes safetensors, and the C table zulm_api_v1 (inst/include/zulm.h) is
  what zuflow and zutsfm build against.

## Required checks

`Where` names the workflow file under `.github/workflows/` that runs the
check. Add `(own)` when that workflow is the package's own rather than a
call to r-actions.

| Check         | Status   | Where               |
| ------------- | -------- | ------------------- |
| sanitizers    | done     | native-checks.yaml  |
| valgrind      | done     | native-checks.yaml  |
| rchk          | done     | native-checks.yaml  |
| gctorture     | done     | native-checks.yaml  |
| analyzers     | done     | native-checks.yaml  |
| alloc-failure | done     | alloc-failure.yaml  |
| mutation      | gap #57  | no C test binary    |
| fuzz          | done     | fuzz.yaml           |
| fuzz-reach    | done     | fuzz.yaml           |

- `alloc-failure` sweeps the four phases of `tools/alloc-exercise.R`
  (store, graph, train, files) in the full profile. Its first sweep found
  the process killed on many paths: #55, for Stage 18.
- `fuzz` runs three targets (`graph`, `files`, `arrow`) with a
  `reach-floor` each. Their oracle is the error contract: a finding is a
  crash, a sanitizer report, `zulm_engine_error`, `zulm_internal_error`
  or an R error without a zulm class. Value oracles in the targets are
  #58.
- Variant sets (design §13.1): `x86_64` is built on the Linux, macOS
  and Windows legs; `neon` by Apple clang on arm64 macOS and by GCC on
  the Linux arm64 row and by clang on the Windows arm64 row of
  R-CMD-check.yaml, where
  tests/testthat/test-variants.R: "the architecture's variants are
  installed" asserts the set. `generic` and `native_generic` are built
  by no leg and are unverified, the maintainer's decision of 2026-12-05
  (#83).
- `sanitizers`, `valgrind` and the hour-long fuzz runs are in the full
  profile only (CLAUDE.md, "Quick checks, a full run before submission").

## Boundaries

One row per boundary the package crosses. An oracle knows the answer:

- a conformance suite or test vectors;
- a reference implementation;
- a round trip;
- equivalent inputs compared;
- the bytes the other side received.

"No crash" is not an oracle.

<!-- markdownlint-disable MD013 -->
| Boundary | Oracle | Carried by |
| --- | --- | --- |
| GGUF read (`zl_load()`) | upstream's `gguf` Python package writes f32, f16 and bf16 files with metadata; every value, shape and key is compared | interop.yaml (`tools/interop/gguf-check.py write`, `tools/interop/gguf-read.R`); tests/testthat/test-fixtures.R: "the transformer block matches PyTorch" |
| GGUF write (`zl_save()`) | `gguf` reads every value, shape and key zulm wrote; a round trip through `zl_load()` | interop.yaml (`tools/interop/gguf-write.R`, `tools/interop/gguf-check.py read`); tests/testthat/test-persist.R: "GGUF round-trips values, shapes and order at f32", "metadata round-trips" |
| GGUF, hostile files | refusals carry `zulm_file_error` and allocate nothing before the file is known to hold the data; types outside GGUF's range are refused | tests/testthat/test-persist.R: "unreadable files are zulm_file_error"; tests/testthat/test-fuzz-findings.R: "a GGUF header claiming more data than the file holds allocates nothing", "a metadata type outside GGUF's range is zulm_file_error" |
| Trainer-state file write (`zl_trainer_save()`) | `gguf` reads the parameters, AdamW's moments and the settings, equal to what zulm reports; a load and a save give the same bytes | interop.yaml (`tools/interop/st-write.R`, `tools/interop/st-check.py`); tests/testthat/test-persist.R: "a trainer-state file round-trips to the same bytes" |
| Trainer-state file read (`zl_trainer_load()`) | training resumed from the file equals training never interrupted; the moments equal an AdamW written in R; a damaged file leaves the trainer as it was | tests/testthat/test-train.R: "training resumed from zl_trainer_save() equals training never interrupted (§15 criterion 13)", "AdamW's moments read through P12 match an R AdamW for three steps"; tests/testthat/test-hostile.R: "a truncated or corrupted trainer-state file leaves the trainer as it was" |
| safetensors read | files the Python `safetensors` package wrote from PyTorch, compared value by value; a real Hub header (Toto 2.0 4M) validated; mutated headers give a zulm error or a valid read | tests/testthat/test-safetensors.R: "a PyTorch file loads with [out, in] as c(in, out), no transposition", "the Toto 2.0 4M header from the Hub parses and validates", "mutated headers give a zulm error or a valid read, never anything else" |
| safetensors write | the `safetensors` package reads every value and the metadata at f32 and f16; bf16 through its header; a round trip at f32, f16 and bf16 | interop.yaml (`tools/interop/st-write.R`, `tools/interop/st-check.py`); tests/testthat/test-safetensors.R: "safetensors round-trips at f32, f16 and bf16" |
| Arrow C stream read | streams nanoarrow builds from R vectors equal those vectors, in every supported type, with offsets, nulls and dictionaries; training from a stream equals training from the same rows as arrays; DuckDB and Parquet streams | tests/testthat/test-arrow.R: "every supported type is read, and others are refused", "array offsets are honoured", "training from an iterator equals training from the same rows as arrays", "missing values are errors with column and row, or masked"; acceptance.yaml (`tools/acceptance/arrow-duckdb.R`) |
| C table `zulm_api_v1` | a C consumer (`tests/testthat/zulmclient`) computes what `zl_forward()`, `zl_rng_normal()` and `zl_state_get()` compute; the header compiles alone as C99 and C++17; a longer table is refused | tests/testthat/test-c-table.R: "a sampler loop in C equals zl_forward() on zl_rng_normal() draws", "a state write in C is the state zl_state_get() reads", "zulm.h compiles on its own as C99 and as C++17", "a consumer built against a longer table is refused" |
| zurand draws in graphs | in-graph draws equal zurand's R draws rounded by design §7.2's rule, at every thread count and split | tests/testthat/test-rng.R: "in-graph draws equal the R draws, at every thread count and split", "R draws are zurand's, rounded by zulm's rule" |
| f16 and bf16 storage | within half a unit in the last place of round-to-nearest, representable values exact; `gguf` reads zulm's f16 and bf16 | tests/testthat/test-params.R: "f16 and bf16 values are within their rounding"; interop.yaml (`tools/interop/gguf-check.py read`) |
| Operations, forward | a base-R implementation of each operation | tests/testthat/test-ops.R: "binary arithmetic broadcasts either way, as ggml repeats", "softmax matches R with masks of every broadcast shape", "rope matches both conventions at full and partial n_dims" |
| Gradients | central finite differences in R | tests/testthat/test-grad.R: "arithmetic gradients agree, with broadcasts either way", "attention pieces and norms have gradients" |
| Modules and losses | PyTorch, through fixtures `tools/make-torch-reference.py` wrote | tests/testthat/test-fixtures.R: "the losses match PyTorch, values and gradients", "a TimesFM-style attention block matches PyTorch" |
| Optimisers | SGD and AdamW written in R | tests/testthat/test-train.R: "an SGD step moves parameters by -lr times the gradient", "clip_norm scales every gradient by min(1, clip / norm)" |
| Thread count | the same results at one, two and four threads | tests/testthat/test-train.R: "training is bit-identical at one, two and four threads"; tests/testthat/test-threads.R: "forward outputs are bit-identical at one, two and four threads, in every variant" |
| Fuzzed bytes (GGUF, safetensors, Arrow, operation sequences) | the error contract: every refusal carries a zulm class, none is an engine or internal error | fuzz.yaml (`tools/fuzz/drive.R`); values compared: gap #58 |
<!-- markdownlint-enable MD013 -->

## Objects

One row per object that outlives the call that made it. "Sequences" is
the test of its out-of-order use (abort then read, use after end, use
after free). The guard columns name the test, or say why the guard
cannot apply.

<!-- markdownlint-disable MD013 -->
| Object | Sequences | Fork | Unwind | Owner |
| --- | --- | --- | --- | --- |
| Store (`zl_params()`) | tests/testthat/test-hostile.R: "a freed store is stale", "a store restored from saveRDS() is stale"; tests/testthat/test-params.R: "tensors keep their addresses as the store grows" | tests/testthat/test-threads.R: "a graph and a trainer made before a fork run in the child as in the parent" | tests/testthat/test-hostile.R: "values are checked", "the memory cap is enforced with both byte counts" | tests/testthat/test-variants.R: "a store and a graph from another variant are stale" |
| Graph (`zl_graph()`) | tests/testthat/test-graph-hostile.R: "tensors are bound to their graph and to build()", "a graph restored from saveRDS() is stale" | tests/testthat/test-threads.R: "a graph and a trainer made before a fork run in the child as in the parent" | tests/testthat/test-graph-hostile.R: "an R error inside build() leaves no graph and no state behind" | tests/testthat/test-train.R: "unreferenced graphs and trainers are collected before memory piles up"; tests/testthat/test-variants.R: "a store and a graph from another variant are stale" |
| Trainer (`zl_trainer()`) | tests/testthat/test-train.R: "a trainer is saved and loaded only between updates"; tests/testthat/test-threads.R: "resizing the pool under live graphs and trainers is safe" | tests/testthat/test-threads.R: "a graph and a trainer made before a fork run in the child as in the parent" | tests/testthat/test-hostile.R: "a truncated or corrupted trainer-state file leaves the trainer as it was" | tests/testthat/test-train.R: "unreferenced graphs and trainers are collected before memory piles up", "a trainer from another variant is stale" |
| State tensor (`zl_state()`) | tests/testthat/test-state.R: "states and parameters keep to their own functions", "a graph that writes state cannot be trained, and states are never trained" | n/a: held in its store's buffer, which the store's fork test covers | tests/testthat/test-state.R: "offset writes land where documented and refuse to overrun" | n/a: freed with its store |
| Graph cache (`zl_graph_cache()`) | tests/testthat/test-state.R: "a graph cache restored from saveRDS() is stale" | n/a: an R environment of graphs, which the graph's fork test covers | n/a: a graph enters the cache only after zl_graph() has returned it | tests/testthat/test-state.R: "the graph cache builds once per shape and evicts under the cap" |
| Arrow iterator (`zl_arrow_batches()`) | tests/testthat/test-arrow.R: "an iterator restored from saveRDS() is stale", "an iterator must match the graph it fills" | n/a: holds no thread or handle of zulm's; any the stream's producer holds are the producer's | gap #61 | tests/testthat/test-arrow.R: "the stream and every array are released exactly once", "an iterator keeps its producer's objects alive" |
| Thread pool (one per session) | tests/testthat/test-threads.R: "resizing the pool under live graphs and trainers is safe" | tests/testthat/test-threads.R: "a forked child trains with two threads" | tests/testthat/test-threads.R: "an interrupt stops a long graph with zulm_interrupt, and the session goes on" | n/a: one per process, rebuilt in a forked child and when the count changes |
| Variant shared object | tests/testthat/test-variants.R: "options(zulm.variant =) forces each usable variant" | n/a: loaded code with no state of its own | tests/testthat/test-variants.R: "a variant this CPU cannot run is refused" | tests/testthat/test-variants.R: "a store and a graph from another variant are stale" (a variant is never unloaded) |
| C-table handles (`zulm_api_v1`) | tests/testthat/test-c-table.R: "a graph restored from a saved session is a stale handle", "a new session key needs the streams registered again" | n/a: borrowed from the R objects above, whose rows cover fork | tests/testthat/test-c-table.R: "failures are return codes", "an Arrow error in batch_fill() is a code and a message, not a jump" | n/a: borrowed; the R object owns what the handle points to |
<!-- markdownlint-enable MD013 -->

## Limits

One row per limit the package enforces. "Straddled by" is the test of
`limit - 1`, `limit` and `limit + 1` on every path that reaches it.

<!-- markdownlint-disable MD013 -->
| Limit | Unit | Straddled by |
| --- | --- | --- |
| `zulm.max_bytes`, a parameter (`zl_param()`, in R and in the store) | bytes: data and 64 per tensor | tests/testthat/test-hostile.R: "the memory cap admits a request of its size and refuses one byte more" |
| `zulm.max_bytes`, a graph's inputs, then its inputs and intermediate tensors | bytes | tests/testthat/test-hostile.R: "the memory cap admits a request of its size and refuses one byte more" |
| `zulm.max_bytes`, a file's tensors (`zl_load()`) | bytes: data and 64 per tensor | tests/testthat/test-hostile.R: "the memory cap admits a request of its size and refuses one byte more" |
| `zulm.max_bytes`, converting a store for saving | bytes | tests/testthat/test-hostile.R: "the memory cap admits a request of its size and refuses one byte more" |
| `zulm.max_bytes`, training (parameters, gradients, two moments) and a gradient's backward graph | bytes | tests/testthat/test-hostile.R: "the memory cap admits a request of its size and refuses one byte more" |
| `zulm.max_bytes`, a graph cache's store and graphs | bytes | tests/testthat/test-state.R: "the graph cache builds once per shape and evicts under the cap" |
| Parameter names | bytes (UTF-8), 1 to 63 | tests/testthat/test-hostile.R: "store arguments are checked" |
| Parameter names in a trainer-state file | bytes, at most 52 | tests/testthat/test-train.R: "trainer-state arguments and parameter names are checked" |
| A view's offset on a gradient path (`ggml_acc()`) | bytes, under 2^30 | tests/testthat/test-train.R: "a view's gradient at an offset of 2^30 bytes is refused, and one below it is not (#52)" |
| `GGML_DEFAULT_GRAPH_SIZE`, a training graph's nodes | nodes and leaves of ggml-opt's largest graph, at most 2048 | tests/testthat/test-train.R: "training graphs past ggml-opt's 2048 nodes are refused, and one at it trains (#56)" |
| Threads (`zl_threads()`) | threads: the cores, 2 under `_R_CHECK_LIMIT_CORES_` | tests/testthat/test-threads.R: "a request is capped at the cores, and at 2 while R CMD check limits cores" |
| Threads, the fixed cap of 512 | threads | n/a: binds only past 512 cores |
| Index inputs (`zl_int()`) | values, int32 | tests/testthat/test-hostile.R: "index values convert to int32 and refuse NA" |
| State writes (`zl_state_set()`) | elements, within the state | tests/testthat/test-state.R: "offset writes land where documented and refuse to overrun" |
| `ZLM_ST_HEADER_CAP`, a safetensors header | bytes, declared length, 100 MiB | gap #59 |
| `ZLM_LOG_CAP`, ggml's log buffer | bytes, 65 536 | gap #60 |
<!-- markdownlint-enable MD013 -->
