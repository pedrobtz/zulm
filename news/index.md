# Changelog

## zulm 0.1.0

- Initial release: computation graphs of tensors, built in R and run on
  the CPU through a bundled ‘ggml’, with automatic differentiation, the
  AdamW and SGD optimisers, pretrained weights from GGUF and safetensors
  files, state tensors for decoding, training batches from Arrow
  streams, and a versioned C interface for other packages.

- Bundles the CPU subset of ‘ggml’ v1.2.0, built once per
  instruction-set level (`baseline`, `sse42` and `avx2` on x86-64,
  `neon` on arm64, Windows included); the best level the CPU supports is
  loaded with the package, and `options(zulm.variant =)` forces another.

- [`zulm_info()`](https://pedrobtz.github.io/zulm/reference/zulm_info.md)
  reports the bundled ‘ggml’ version, the variant loaded, and the CPU
  features it was built for.

- Installing from source with `ZULM_CFLAGS` and `ZULM_CXXFLAGS` set
  builds one variant for the local CPU (not on Windows).

- Parameter stores:
  [`zl_params()`](https://pedrobtz.github.io/zulm/reference/zl_params.md),
  [`zl_param()`](https://pedrobtz.github.io/zulm/reference/zl_params.md)
  with `init` and `type` (`"f32"`, `"f16"` or `"bf16"`),
  [`zl_param_get()`](https://pedrobtz.github.io/zulm/reference/zl_params.md),
  [`zl_param_set()`](https://pedrobtz.github.io/zulm/reference/zl_params.md),
  [`zl_param_names()`](https://pedrobtz.github.io/zulm/reference/zl_params.md),
  [`zl_param_count()`](https://pedrobtz.github.io/zulm/reference/zl_params.md)
  and
  [`zl_param_tensor()`](https://pedrobtz.github.io/zulm/reference/zl_params.md);
  initialisers
  [`zl_init_normal()`](https://pedrobtz.github.io/zulm/reference/zl_init_normal.md),
  [`zl_init_uniform()`](https://pedrobtz.github.io/zulm/reference/zl_init_normal.md),
  [`zl_init_zeros()`](https://pedrobtz.github.io/zulm/reference/zl_init_normal.md)
  and
  [`zl_init_ones()`](https://pedrobtz.github.io/zulm/reference/zl_init_normal.md),
  drawing from ‘zurand’ under a key derived from the parameter’s name.

- [`zl_save()`](https://pedrobtz.github.io/zulm/reference/zl_save.md)
  and
  [`zl_load()`](https://pedrobtz.github.io/zulm/reference/zl_save.md)
  write and read stores as GGUF files, with metadata, at f32, f16 or
  bf16.
  [`zl_load()`](https://pedrobtz.github.io/zulm/reference/zl_save.md)
  checks that the file holds every tensor’s data before it reserves
  memory for them.

- Every error inherits `zulm_error` and every warning `zulm_warning`;
  see
  [`?"zulm-conditions"`](https://pedrobtz.github.io/zulm/reference/zulm-conditions.md)
  for the classes. Allocations are checked against
  `getOption("zulm.max_bytes")` (4 GiB by default).

- When the system runs out of memory, building or running a graph,
  training, or reading and writing a file is a `zulm_memory_error`
  rather than a crash, and the session goes on
  ([\#55](https://github.com/pedrobtz/zulm/issues/55)). A trainer whose
  step ran out of memory cannot be used again and is a
  `zulm_stale_error`.

- Graphs:
  [`zl_graph()`](https://pedrobtz.github.io/zulm/reference/zl_graph.md)
  builds a graph once from an R function,
  [`zl_int()`](https://pedrobtz.github.io/zulm/reference/zl_graph.md)
  declares integer inputs,
  [`zl_forward()`](https://pedrobtz.github.io/zulm/reference/zl_graph.md)
  runs it any number of times on new inputs, and
  [`zl_graph_info()`](https://pedrobtz.github.io/zulm/reference/zl_graph.md)
  describes it.

- Operations on tensors inside a graph: `+`, `-`, `*`, `/` with
  broadcasting,
  [`zl_scale()`](https://pedrobtz.github.io/zulm/reference/zl-arith.md),
  [`zl_sum()`](https://pedrobtz.github.io/zulm/reference/zl-arith.md),
  [`zl_sum_rows()`](https://pedrobtz.github.io/zulm/reference/zl-arith.md),
  [`zl_mean_rows()`](https://pedrobtz.github.io/zulm/reference/zl-arith.md),
  [`zl_cumsum()`](https://pedrobtz.github.io/zulm/reference/zl-arith.md),
  the elementwise functions
  ([`zl_sqr()`](https://pedrobtz.github.io/zulm/reference/zl-arith.md)
  to
  [`zl_tanh()`](https://pedrobtz.github.io/zulm/reference/zl-arith.md),
  [`zl_gelu()`](https://pedrobtz.github.io/zulm/reference/zl-arith.md)),
  [`zl_swiglu()`](https://pedrobtz.github.io/zulm/reference/zl-arith.md),
  [`zl_crossprod()`](https://pedrobtz.github.io/zulm/reference/zl-shape.md),
  [`zl_reshape()`](https://pedrobtz.github.io/zulm/reference/zl-shape.md),
  [`zl_permute()`](https://pedrobtz.github.io/zulm/reference/zl-shape.md),
  [`zl_t()`](https://pedrobtz.github.io/zulm/reference/zl-shape.md),
  [`zl_cont()`](https://pedrobtz.github.io/zulm/reference/zl-shape.md),
  [`zl_view()`](https://pedrobtz.github.io/zulm/reference/zl-shape.md),
  [`zl_concat()`](https://pedrobtz.github.io/zulm/reference/zl-shape.md),
  [`zl_pad()`](https://pedrobtz.github.io/zulm/reference/zl-shape.md),
  [`zl_get_rows()`](https://pedrobtz.github.io/zulm/reference/zl-shape.md),
  [`zl_where()`](https://pedrobtz.github.io/zulm/reference/zl-select.md),
  [`zl_clamp()`](https://pedrobtz.github.io/zulm/reference/zl-select.md),
  [`zl_tri()`](https://pedrobtz.github.io/zulm/reference/zl-select.md),
  [`zl_softmax()`](https://pedrobtz.github.io/zulm/reference/zl-attention.md)
  with masks,
  [`zl_causal_mask()`](https://pedrobtz.github.io/zulm/reference/zl-attention.md),
  [`zl_rope()`](https://pedrobtz.github.io/zulm/reference/zl-attention.md)
  in both conventions,
  [`zl_rms_norm()`](https://pedrobtz.github.io/zulm/reference/zl-attention.md),
  [`zl_layer_norm()`](https://pedrobtz.github.io/zulm/reference/zl-attention.md),
  the losses
  [`zl_cross_entropy()`](https://pedrobtz.github.io/zulm/reference/zl-loss.md),
  [`zl_mse()`](https://pedrobtz.github.io/zulm/reference/zl-loss.md) and
  [`zl_mae()`](https://pedrobtz.github.io/zulm/reference/zl-loss.md),
  and
  [`zl_cast()`](https://pedrobtz.github.io/zulm/reference/zl_cast.md).

- Every argument ‘ggml’ would assert on is checked first; an assertion
  that still happens while a graph is built is `zulm_engine_error`.

- ‘ggml’’s log becomes messages of class `zulm_message`, at the level of
  `options(zulm.log =)` (`"warn"` by default).

- Training:
  [`zl_adamw()`](https://pedrobtz.github.io/zulm/reference/zl_adamw.md)
  and
  [`zl_sgd()`](https://pedrobtz.github.io/zulm/reference/zl_adamw.md)
  describe optimisers;
  [`zl_trainer()`](https://pedrobtz.github.io/zulm/reference/zl_trainer.md)
  prepares a graph with a `loss` for training through ‘ggml-opt’, with
  gradient accumulation and global-norm clipping (`clip_norm`);
  [`zl_step()`](https://pedrobtz.github.io/zulm/reference/zl_trainer.md)
  trains on one batch,
  [`zl_grad()`](https://pedrobtz.github.io/zulm/reference/zl_trainer.md)
  returns a parameter’s gradient, and
  [`zl_reset()`](https://pedrobtz.github.io/zulm/reference/zl_trainer_save.md)
  clears the optimiser’s state.
  [`zl_tanh()`](https://pedrobtz.github.io/zulm/reference/zl-arith.md),
  [`zl_concat()`](https://pedrobtz.github.io/zulm/reference/zl-shape.md),
  [`zl_tri()`](https://pedrobtz.github.io/zulm/reference/zl-select.md)
  and
  [`zl_causal_mask()`](https://pedrobtz.github.io/zulm/reference/zl-attention.md)
  have gradients. An operation without a gradient between a parameter
  and the loss is refused with `zulm_unsupported_backward`, naming it
  and its call. A graph whose training graphs would hold more than the
  2048 nodes ‘ggml-opt’ allows is refused with `zulm_invalid_argument`
  before ‘ggml-opt’ sees it
  ([\#56](https://github.com/pedrobtz/zulm/issues/56)).

- [`zl_trainer_save()`](https://pedrobtz.github.io/zulm/reference/zl_trainer_save.md)
  and
  [`zl_trainer_load()`](https://pedrobtz.github.io/zulm/reference/zl_trainer_save.md)
  save a trainer’s parameters and optimiser state (AdamW’s moments and
  the step counts) to one GGUF file and restore it into a trainer built
  the same way. Training resumed this way equals training that never
  stopped, bit for bit. A file whose parameters, optimiser or
  `accumulate` differ from the trainer’s, and a save in the middle of an
  accumulation period, are refused.
  [`zl_load()`](https://pedrobtz.github.io/zulm/reference/zl_save.md)
  reads such a file’s parameters.

- [`zl_graph()`](https://pedrobtz.github.io/zulm/reference/zl_graph.md)
  and
  [`zl_trainer()`](https://pedrobtz.github.io/zulm/reference/zl_trainer.md)
  collect garbage when graphs and trainers no longer referenced hold
  over 128 MB, which R’s collector does not see.

- The bundled ‘ggml’ carries patches for the gradients of `SUB` and
  `DIV` with broadcasting, for gradient clipping in ‘ggml-opt’, and for
  reading and setting ‘ggml-opt’’s optimiser state.

- A NaN reaching
  [`zl_softmax()`](https://pedrobtz.github.io/zulm/reference/zl-attention.md)
  no longer stops R, a transposed column enters arithmetic and other
  kernels correctly, and graphs reserve memory as they grow rather than
  for the largest graph.
  [`zl_rope()`](https://pedrobtz.github.io/zulm/reference/zl-attention.md)
  refuses an odd head width, which ‘ggml’’s kernel would copy past.

- Random numbers come from ‘zurand’:
  [`zl_seed()`](https://pedrobtz.github.io/zulm/reference/zl_seed.md)
  sets the session key,
  [`zl_rng_uniform()`](https://pedrobtz.github.io/zulm/reference/zl_rng_uniform.md)
  and
  [`zl_rng_normal()`](https://pedrobtz.github.io/zulm/reference/zl_rng_uniform.md)
  draw in R, and
  [`zl_noise_uniform()`](https://pedrobtz.github.io/zulm/reference/zl_noise_normal.md)
  and
  [`zl_noise_normal()`](https://pedrobtz.github.io/zulm/reference/zl_noise_normal.md)
  draw inside a graph, anew at each training step. Draws do not depend
  on the thread count or on how a batch is split.

- Reported losses
  ([`zl_cross_entropy()`](https://pedrobtz.github.io/zulm/reference/zl-loss.md),
  [`zl_mse()`](https://pedrobtz.github.io/zulm/reference/zl-loss.md),
  [`zl_mae()`](https://pedrobtz.github.io/zulm/reference/zl-loss.md),
  from
  [`zl_step()`](https://pedrobtz.github.io/zulm/reference/zl_trainer.md)
  and
  [`zl_forward()`](https://pedrobtz.github.io/zulm/reference/zl_graph.md))
  are fixed-order sums of per-row values, so they are the same at any
  thread count.

- Modules:
  [`zl_linear()`](https://pedrobtz.github.io/zulm/reference/zl-modules.md),
  [`zl_embedding()`](https://pedrobtz.github.io/zulm/reference/zl-modules.md),
  [`zl_norm()`](https://pedrobtz.github.io/zulm/reference/zl-modules.md),
  [`zl_attention()`](https://pedrobtz.github.io/zulm/reference/zl-modules.md),
  [`zl_mlp()`](https://pedrobtz.github.io/zulm/reference/zl-modules.md),
  [`zl_block()`](https://pedrobtz.github.io/zulm/reference/zl-modules.md),
  [`zl_adaln()`](https://pedrobtz.github.io/zulm/reference/zl-modules.md)
  and
  [`zl_time_embedding()`](https://pedrobtz.github.io/zulm/reference/zl-modules.md)
  declare their parameters in a store and return functions of tensors.
  They, the losses and two attention blocks in the styles of TimesFM and
  Toto are checked against PyTorch.

- For training transformers:
  [`zl_dropout()`](https://pedrobtz.github.io/zulm/reference/zl_dropout.md)
  drops elements at random, anew at each step and the same at any thread
  count;
  [`zl_attention()`](https://pedrobtz.github.io/zulm/reference/zl-modules.md)’s
  function takes a second sequence, `memory`, for cross-attention, and a
  `dropout` rate for its weights; `zl_gelu(approximate = "tanh")` has a
  gradient, and
  [`zl_mlp()`](https://pedrobtz.github.io/zulm/reference/zl-modules.md)
  offers it as `act = "gelu"`.

- Gradients of matrix products are computed four rows at a time, which
  makes training a small transformer up to twice as fast, with the same
  results to the last bit.

- [`zl_threads()`](https://pedrobtz.github.io/zulm/reference/zl_threads.md)
  sets the number of threads for the session, capped at the available
  cores and at 2 while `R CMD check` limits cores. One persistent pool
  serves every computation, and is recreated in a forked process. A
  computation can be interrupted; it then signals `zulm_interrupt`.

- safetensors:
  [`zl_safetensors_read()`](https://pedrobtz.github.io/zulm/reference/zl_safetensors_read.md),
  [`zl_load_safetensors()`](https://pedrobtz.github.io/zulm/reference/zl_safetensors_read.md)
  (with a name map) and
  [`zl_save_safetensors()`](https://pedrobtz.github.io/zulm/reference/zl_safetensors_read.md).
  PyTorch’s `[out, in]` weights load as `c(in, out)` with no
  transposition.

- Half-precision weights: `zl_load(keep_types = TRUE)` and
  [`zl_load_safetensors()`](https://pedrobtz.github.io/zulm/reference/zl_safetensors_read.md)
  keep f16 and bf16 parameters in their type, and
  `zl_param_names(types = TRUE)` reports types. The documentation states
  their cost in precision.

- State tensors:
  [`zl_state()`](https://pedrobtz.github.io/zulm/reference/zl_state.md)
  declares a persistent tensor that graphs read through
  [`zl_param_tensor()`](https://pedrobtz.github.io/zulm/reference/zl_params.md)
  and write with
  [`zl_state_write()`](https://pedrobtz.github.io/zulm/reference/zl_state.md);
  [`zl_state_get()`](https://pedrobtz.github.io/zulm/reference/zl_state.md)
  and
  [`zl_state_set()`](https://pedrobtz.github.io/zulm/reference/zl_state.md),
  with `offset`, read and write it from R. States are neither trained
  nor saved. A key-value cache for incremental decoding is built from
  them.

- [`zl_graph_cache()`](https://pedrobtz.github.io/zulm/reference/zl_graph_cache.md)
  builds a graph per new set of input shapes for
  [`zl_forward()`](https://pedrobtz.github.io/zulm/reference/zl_graph.md),
  and frees the least recently used under `getOption("zulm.max_bytes")`.

- [`zl_crossprod()`](https://pedrobtz.github.io/zulm/reference/zl-shape.md)
  accepts a transposed vector as its first argument, as
  [`zl_attention()`](https://pedrobtz.github.io/zulm/reference/zl-modules.md)
  makes for a single position.

- [`zl_flash_attention()`](https://pedrobtz.github.io/zulm/reference/zl_flash_attention.md)
  is ‘ggml’’s fused attention, forward only: it agrees with the plain
  form within f32 rounding, gives the same bits at any thread count, and
  attends over long contexts in memory linear in their length.

- Arrow streams:
  [`zl_arrow_batches()`](https://pedrobtz.github.io/zulm/reference/zl_arrow_batches.md)
  reads record batches from ‘DuckDB’, Parquet or ‘arrow’ through
  ‘nanoarrow’ into batches of exactly `rows` rows, with missing values
  as errors or masks and the last batch dropped or padded;
  [`zl_step()`](https://pedrobtz.github.io/zulm/reference/zl_trainer.md)
  and
  [`zl_forward()`](https://pedrobtz.github.io/zulm/reference/zl_graph.md)
  take the iterator as `data`, and
  [`zl_next()`](https://pedrobtz.github.io/zulm/reference/zl_arrow_batches.md)
  returns a batch as R arrays.
  [`zl_int()`](https://pedrobtz.github.io/zulm/reference/zl_graph.md)
  marks integer columns in its `map`.

- The C table: `inst/include/zulm.h` declares `zulm_api`, registered as
  `zulm_api_v1`, for packages with `LinkingTo: zulm`. From C they run
  graphs built in R, write inputs, read outputs, read and write
  parameters and state tensors, draw from named streams under the
  session key, and fill inputs from an Arrow iterator. Failures are
  return codes with a message, never R errors.

- Three articles on the website (they are not built with the package):
  Get started trains a forecaster for a monthly series, “Training a
  model” trains a small event-sequence model and samples from it, and
  “Running a pretrained block” runs an attention block exported by
  PyTorch and decodes through a cache.

- Fuzzing (`tools/fuzz/`) found, and this version fixes:

  - sizes, offsets and axes of 2^31 or more, or `NA`, reached ‘ggml’ as
    negative numbers; they are `zulm_invalid_argument`;
  - an invalid choice, such as `zl_tri(x, "x")`, gave an unclassed
    error; it is `zulm_invalid_argument`;
  - [`zl_param()`](https://pedrobtz.github.io/zulm/reference/zl_params.md)
    allocated the initial values of a parameter larger than
    `getOption("zulm.max_bytes")` before refusing it;
  - training graphs whose gradients ‘ggml’ cannot carry back through a
    permutation, cross-entropy labels that depend on a parameter, and a
    half-precision product whose second operand needs a gradient,
    reached ‘ggml’ assertions; they are `zulm_unsupported_backward`;
  - gradient clipping stopped R with a ‘ggml’ assertion on a permuted
    parameter whose first dimension was 1 (patch P7);
  - a GGUF file with an invalid metadata type was undefined behaviour in
    ‘ggml’’s reader (patch P11).

- A critical review before release found, and this version fixes:

  - [`zl_pad()`](https://pedrobtz.github.io/zulm/reference/zl-shape.md),
    [`zl_crossprod()`](https://pedrobtz.github.io/zulm/reference/zl-shape.md),
    [`zl_concat()`](https://pedrobtz.github.io/zulm/reference/zl-shape.md)
    and the noise functions could make a tensor whose size wrapped past
    2^64 bytes and crash in
    [`zl_forward()`](https://pedrobtz.github.io/zulm/reference/zl_graph.md);
    such tensors are `zulm_memory_error`
    ([\#67](https://github.com/pedrobtz/zulm/issues/67));
  - an input of more than 2^62 bytes under
    `options(zulm.max_bytes = Inf)` stopped R with a ‘ggml’ assertion;
    it is `zulm_shape_error`
    ([\#68](https://github.com/pedrobtz/zulm/issues/68));
  - [`zl_save_safetensors()`](https://pedrobtz.github.io/zulm/reference/zl_safetensors_read.md)
    wrote an unreadable file when a parameter was named `__metadata__`;
    the name is refused
    ([\#69](https://github.com/pedrobtz/zulm/issues/69));
  - GGUF integer metadata of -2^31 read as `NA`; it reads as a number
    ([\#70](https://github.com/pedrobtz/zulm/issues/70));
  - [`zl_adamw()`](https://pedrobtz.github.io/zulm/reference/zl_adamw.md)
    accepted betas of 1, which turn every parameter into `NaN`; betas
    must be below 1 in f32
    ([\#71](https://github.com/pedrobtz/zulm/issues/71));
  - GGUF error messages held control bytes
    ([\#73](https://github.com/pedrobtz/zulm/issues/73));
  - graphs with many constants, such as many
    [`zl_time_embedding()`](https://pedrobtz.github.io/zulm/reference/zl-modules.md)
    calls, failed to finish
    ([\#74](https://github.com/pedrobtz/zulm/issues/74));
  - safetensors dimensions past R’s integer range gave an unclassed
    error ([\#75](https://github.com/pedrobtz/zulm/issues/75)), and a
    0-d tensor could not fill a parameter of one value
    ([\#76](https://github.com/pedrobtz/zulm/issues/76));
  - GGUF tensors with empty or invalid UTF-8 names loaded; they are
    `zulm_file_error`
    ([\#77](https://github.com/pedrobtz/zulm/issues/77));
  - `zl_seed(-1)` gave an unclassed error
    ([\#78](https://github.com/pedrobtz/zulm/issues/78));
  - the GGUF metadata key `general.alignment` reached a ‘ggml’
    assertion; it is reserved
    ([\#79](https://github.com/pedrobtz/zulm/issues/79)).
