# What the fuzz targets (tools/fuzz/, design §11) found, pinned: each case
# reached an unclassed error, a ggml assertion or undefined behaviour
# before it was fixed.

test_that("sizes of 2^31 and NA are refused, not passed to ggml as -2^31", {
  p <- zl_params()
  run <- function(f) zl_graph(function(x) f(x$a), p, inputs = list(a = c(2, 3)))
  expect_error(
    run(function(a) zl_pad(a, after = 2^31)),
    class = "zulm_invalid_argument"
  )
  expect_error(
    run(function(a) zl_rope(a, a, n_dims = NA)),
    class = "zulm_invalid_argument"
  )
  expect_error(
    run(function(a) zl_time_embedding(a, dim = 2^31)),
    class = "zulm_invalid_argument"
  )
})

test_that("a choice outside the allowed values is zulm_invalid_argument", {
  p <- zl_params()
  run <- function(f) zl_graph(function(x) f(x$a), p, inputs = list(a = c(2, 2)))
  expect_error(run(function(a) zl_tri(a, "x")), class = "zulm_invalid_argument")
  expect_error(
    run(function(a) zl_gelu(a, approximate = "x")),
    class = "zulm_invalid_argument"
  )
  expect_error(run(function(a) zl_tri(a, NA)), class = "zulm_invalid_argument")
  # partial matching still works, as with match.arg()
  expect_s3_class(run(function(a) zl_tri(a, "upper_s")), "zl_graph")
  expect_error(
    zl_mlp(p, "m", 2, 4, act = "x"),
    class = "zulm_invalid_argument"
  )
})

test_that("a parameter larger than the memory cap is refused before R allocates it", {
  p <- zl_params()
  err <- expect_error(
    zl_param(p, "w", c(1e5, 1e5), init = zl_init_ones()),
    class = "zulm_memory_error"
  )
  expect_identical(err$requested, 4e10 + 64)
  expect_identical(zl_param_names(p), character())
})

test_that("an operation on a permuted view with unit dimensions copies it first", {
  p <- zl_params()
  g <- zl_graph(
    function(x) zl_scale(zl_permute(x$a, c(4, 3, 2, 1)), 2),
    p,
    inputs = list(a = c(1, 1, 1, 4))
  )
  out <- zl_forward(g, list(a = array(1:4, c(1, 1, 1, 4))))$output
  expect_identical(as.vector(out), c(2, 4, 6, 8))
})

test_that("gradients ggml cannot carry back through a permutation are refused", {
  # a copy of a permuted gradient: ggml's CONT backward asserts contiguity
  expect_error(
    train_once(
      function(w) zl_permute(zl_cont(w), c(4, 3, 2, 1)),
      dim = c(3, 1, 8, 2)
    ),
    class = "zulm_unsupported_backward"
  )
  # a broadcast operand's gradient, reduced from rows that are not dense
  expect_error(
    train_once(function(w) zl_permute(w + zl_sum_rows(w), c(2, 1, 3, 4))),
    class = "zulm_unsupported_backward"
  )
  # a parameter handed two gradients, the first with rows not dense
  expect_error(
    train_once(function(w) zl_permute(w + w, c(2, 1, 3, 4))),
    class = "zulm_unsupported_backward"
  )
  # a node handed two transposed gradients by views that are canonical
  # again (t(t(w))), which the forward layout does not show
  expect_error(
    train_once(
      function(w) {
        h <- zl_t(w)
        zl_t(h) - zl_t(h)
      },
      dim = c(8, 4)
    ),
    class = "zulm_unsupported_backward"
  )
  # a node handed two gradients, one with rows not dense
  expect_error(
    train_once(function(w) {
      h <- w + zl_sqr(w)
      zl_permute(h, c(2, 1, 3, 4)) + h
    }),
    class = "zulm_unsupported_backward"
  )
})

test_that("permutations whose gradients ggml can carry still train", {
  # the first axis stays first: rows stay dense
  expect_true(is.finite(train_once(function(w) {
    zl_permute(w * w, c(1, 3, 2, 4))
  })))
  # a parameter permuted once, its gradient copied by ggml-opt
  expect_true(is.finite(train_once(function(w) zl_permute(w, c(2, 1, 3, 4)))))
  expect_true(is.finite(train_once(function(w) {
    zl_permute(zl_reshape(w, c(16, 16)), c(2, 1))
  })))
})

test_that("clipping reads a parameter's permuted gradient through dense rows (patch P7)", {
  loss <- train_once(
    function(w) zl_permute(w, c(4, 3, 2, 1)),
    dim = c(1, 1, 1, 4),
    clip_norm = 1
  )
  expect_identical(loss, 4)
})

test_that("labels that depend on a parameter are refused in training", {
  p <- zl_params()
  zl_param(p, "w", c(3, 2), init = zl_init_ones())
  g <- zl_graph(
    function(x) {
      list(
        loss = zl_cross_entropy(x$logits, zl_softmax(zl_param_tensor(p, "w")))
      )
    },
    p,
    inputs = list(logits = c(3, 2)),
    loss = "loss"
  )
  expect_error(zl_trainer(g, zl_sgd()), class = "zulm_unsupported_backward")
})

test_that("a half-precision product cannot carry a gradient to its second operand", {
  p <- zl_params()
  zl_param(p, "w", c(4, 3), init = zl_init_ones())
  g <- zl_graph(
    function(x) {
      list(
        loss = zl_sum(zl_crossprod(
          zl_cast(x$a, "f16"),
          zl_param_tensor(p, "w")
        ))
      )
    },
    p,
    inputs = list(a = c(4, 2)),
    loss = "loss"
  )
  expect_error(zl_trainer(g, zl_sgd()), class = "zulm_unsupported_backward")
  # forward, the same product runs
  out <- zl_forward(g, list(a = matrix(1, 4, 2)))$loss
  expect_identical(out, 24)
})

test_that("a metadata type outside GGUF's range is zulm_file_error", {
  # was patch P11 until ggml 1.2.0, which reads the type into an int32_t:
  # loading such a value into a gguf_type was undefined behaviour
  p <- zl_params()
  zl_param(p, "w", 2)
  path <- withr::local_tempfile(fileext = ".gguf")
  zl_save(p, path, metadata = list(zzzz = 1, yyyy = c(1, 2)))
  # a key-value pair is the key, the value's type (i32), then the value;
  # an array's type is followed by its element type (i32) and length
  cases <- list(
    gguf_poke(path, "zzzz", 0L, 999L),
    gguf_poke(path, "zzzz", 0L, -1L),
    gguf_poke(path, "yyyy", 4L, 999L),
    gguf_poke(path, "yyyy", 4L, -1L),
    gguf_poke(path, "yyyy", 4L, 9L), # an array of arrays
    gguf_poke(path, "zzzz") # cut before the type
  )
  withr::defer(unlink(unlist(cases)))
  expect_s3_class(zl_load(path), "zl_params")
  for (bad in cases) {
    expect_error(zl_load(bad), class = "zulm_file_error")
  }
})

test_that("a tensor type outside ggml's range is zulm_file_error", {
  # was patch P9 until ggml 1.2.0, as above for a ggml_type
  p <- zl_params()
  zl_param(p, "zzzz", c(2, 2))
  path <- withr::local_tempfile(fileext = ".gguf")
  zl_save(p, path)
  # tensor info: the name, n_dims (u32), ne (n_dims x i64), type (i32)
  cases <- list(
    gguf_poke(path, "zzzz", 4L + 8L * 2L, 999L),
    gguf_poke(path, "zzzz", 4L + 8L * 2L, -1L),
    gguf_poke(path, "zzzz", 4L + 8L * 2L, 4L) # a removed type
  )
  withr::defer(unlink(unlist(cases)))
  expect_s3_class(zl_load(path), "zl_params")
  for (bad in cases) {
    expect_error(zl_load(bad), class = "zulm_file_error")
  }
})

test_that("a causal mask on non-square scores runs instead of asserting", {
  # ggml 1.0 replaced DIAG_MASK_INF with TRI, which asserts square
  # matrices; the fuzz target for graphs reached that assertion
  p <- zl_params()
  g <- zl_graph(function(x) zl_causal_mask(x$a), p, inputs = list(a = c(3, 2)))
  out <- zl_forward(g, list(a = matrix(1, 3, 2)))$output
  expect_identical(out, matrix(c(1, -Inf, -Inf, 1, 1, -Inf), 3, 2))
})

test_that("a GGUF header claiming more data than the file holds allocates nothing", {
  # the files target grew to 4 GiB on a short file whose tensor fit under
  # the memory cap: zl_load() reserved the store before reading the data
  p <- zl_params()
  zl_param(p, "zzzz", c(2, 2))
  path <- withr::local_tempfile(fileext = ".gguf")
  zl_save(p, path)
  # ne (2 x i64) after the name and n_dims: claim 65536 x 65536 f32, 16 GiB,
  # past the default cap, so a reservation would fail as zulm_memory_error
  big <- gguf_poke(path, "zzzz", 4L, 65536L)
  bigger <- gguf_poke(big, "zzzz", 12L, 65536L)
  withr::defer(unlink(c(big, bigger)))
  expect_error(zl_load(bigger), class = "zulm_file_error")
  # the file ends with the 16 bytes of data and 16 of alignment padding:
  # cutting into the padding loads, cutting into the data is refused
  bytes <- readBin(path, "raw", file.size(path))
  cut <- function(k) {
    out <- tempfile(fileext = ".gguf")
    writeBin(bytes[seq_len(length(bytes) - k)], out)
    out
  }
  cuts <- lapply(c(15L, 16L, 17L), cut)
  withr::defer(unlink(unlist(cuts)))
  expect_identical(
    zl_param_get(zl_load(cuts[[1]]), "zzzz"),
    zl_param_get(p, "zzzz")
  )
  expect_identical(
    zl_param_get(zl_load(cuts[[2]]), "zzzz"),
    zl_param_get(p, "zzzz")
  )
  expect_error(zl_load(cuts[[3]]), class = "zulm_file_error")
})

test_that("rope refuses an odd head width instead of copying past it", {
  # ggml's kernel copies the channels past n_dims in pairs: with an odd
  # first dimension it read and wrote one element past each row (ASan)
  p <- zl_params()
  run <- function(d, n_dims) {
    zl_graph(
      function(x) zl_rope(x$a, x$i, n_dims),
      p,
      inputs = list(a = d, i = zl_int(d[3]))
    )
  }
  expect_error(run(c(5, 2, 3), 4), class = "zulm_shape_error")
  expect_error(run(c(3, 1, 2), 2), class = "zulm_shape_error")
  # an even width with a partial rotation still builds and copies the rest
  g <- run(c(6, 1, 2), 4)
  x <- array(seq_len(12), c(6, 1, 2))
  out <- zl_forward(g, list(a = x, i = c(0L, 0L)))$output
  expect_identical(out, x + 0)
})
