test_that("AdamW and SGD fit a linear model", {
  withr::local_seed(50)
  d <- linear_data()
  for (opt in list(zl_adamw(lr = 0.05), zl_sgd(lr = 0.2))) {
    p <- zl_params()
    zl_param(p, "w", c(3, 1), init = zl_init_zeros())
    tr <- zl_trainer(linear_graph(p), opt)
    first <- zl_step(tr, d)
    for (i in 1:300) {
      last <- zl_step(tr, d)
    }
    expect_lt(last, first * 1e-3)
    expect_equal(
      as.vector(zl_param_get(p, "w")),
      c(1, -2, 0.5),
      tolerance = 1e-2
    )
  }
})

test_that("an SGD step moves parameters by -lr times the gradient", {
  withr::local_seed(51)
  d <- linear_data()
  p <- zl_params()
  zl_param(p, "w", c(3, 1), init = zl_init_uniform(1))
  tr <- zl_trainer(linear_graph(p), zl_sgd(lr = 0.1))
  zl_forward(linear_graph(p), d)
  w0 <- zl_param_get(p, "w")
  zlm_write <- zulm:::zlm_write_inputs
  zlm_write(tr$graph, d)
  gr <- zl_grad(tr, "w")
  zl_step(tr, d, lr = 0.1)
  expect_equal(zl_param_get(p, "w"), w0 - 0.1 * gr, tolerance = 1e-6)
})

test_that("clip_norm scales every gradient by min(1, clip / norm)", {
  withr::local_seed(52)
  d <- linear_data()
  p <- zl_params()
  zl_param(p, "w", c(3, 1), init = zl_init_uniform(2))
  zl_param(p, "b", c(1, 1), init = zl_init_uniform(2))
  g <- zl_graph(
    function(x) {
      list(
        loss = zl_mse(
          zl_crossprod(zl_param_tensor(p, "w"), x$x) + zl_param_tensor(p, "b"),
          x$y
        )
      )
    },
    p,
    inputs = list(x = c(3, 8), y = c(1, 8)),
    loss = "loss"
  )
  tr <- zl_trainer(g, zl_sgd(lr = 0.1), clip_norm = 0.5)
  zulm:::zlm_write_inputs(g, d)
  gw <- zl_grad(tr, "w")
  gb <- zl_grad(tr, "b")
  norm <- sqrt(sum(gw^2) + sum(gb^2))
  expect_gt(norm, 0.5)
  scale <- min(1, 0.5 / norm)
  w0 <- zl_param_get(p, "w")
  b0 <- zl_param_get(p, "b")
  zl_step(tr, d)
  expect_equal(zl_param_get(p, "w"), w0 - 0.1 * scale * gw, tolerance = 1e-5)
  expect_equal(zl_param_get(p, "b"), b0 - 0.1 * scale * gb, tolerance = 1e-5)
  # a large clip leaves the step unchanged
  q <- zl_params()
  zl_param(q, "w", c(3, 1), init = zl_init_uniform(2))
  tq <- zl_trainer(linear_graph(q), zl_sgd(lr = 0.1), clip_norm = 1e6)
  zulm:::zlm_write_inputs(tq$graph, d)
  gq <- zl_grad(tq, "w")
  wq <- zl_param_get(q, "w")
  zl_step(tq, d)
  expect_equal(zl_param_get(q, "w"), wq - 0.1 * gq, tolerance = 1e-5)
})

test_that("accumulate sums gradients and updates every k batches", {
  withr::local_seed(53)
  d1 <- linear_data()
  d2 <- linear_data()
  p <- zl_params()
  zl_param(p, "w", c(3, 1), init = zl_init_uniform(1))
  tr <- zl_trainer(linear_graph(p), zl_sgd(lr = 0.1), accumulate = 2L)
  w0 <- zl_param_get(p, "w")
  zulm:::zlm_write_inputs(tr$graph, d1)
  g1 <- zl_grad(tr, "w")
  zulm:::zlm_write_inputs(tr$graph, d2)
  g2 <- zl_grad(tr, "w")
  zl_step(tr, d1)
  expect_identical(zl_param_get(p, "w"), w0)
  zl_step(tr, d2)
  expect_equal(zl_param_get(p, "w"), w0 - 0.1 * (g1 + g2), tolerance = 1e-5)
})

test_that("zl_reset() restarts AdamW from fresh state", {
  withr::local_seed(54)
  d <- linear_data()
  run <- function(reset) {
    p <- zl_params()
    zl_param(p, "w", c(3, 1), init = zl_init_zeros())
    tr <- zl_trainer(linear_graph(p), zl_adamw(lr = 0.01))
    for (i in 1:5) {
      zl_step(tr, d)
    }
    zl_param_set(p, "w", matrix(0, 3, 1))
    if (reset) {
      zl_reset(tr)
    }
    zl_step(tr, d)
    zl_param_get(p, "w")
  }
  fresh <- {
    p <- zl_params()
    zl_param(p, "w", c(3, 1), init = zl_init_zeros())
    tr <- zl_trainer(linear_graph(p), zl_adamw(lr = 0.01))
    zl_step(tr, d)
    zl_param_get(p, "w")
  }
  expect_identical(run(TRUE), fresh)
  expect_false(identical(run(FALSE), fresh))
})

test_that("a non-finite loss warns", {
  p <- zl_params()
  zl_param(p, "w", 2, init = zl_init_ones())
  g <- zl_graph(
    function(x) list(loss = zl_sum(zl_log(zl_param_tensor(p, "w") * x$x))),
    p,
    list(x = 2),
    loss = "loss"
  )
  tr <- zl_trainer(g, zl_sgd(lr = 0.1))
  expect_warning(
    zl_step(tr, list(x = c(-1, -1))),
    class = "zulm_nonfinite_warning"
  )
})

test_that("operations without a gradient are refused before ggml sees them", {
  p <- zl_params()
  zl_param(p, "w", c(4, 3))
  refuse <- function(f, op) {
    g <- zl_graph(
      function(x) list(loss = zl_sum(f(zl_param_tensor(p, "w")) * x$x)),
      p,
      list(x = c(4, 3)),
      loss = "loss"
    )
    err <- expect_error(
      zl_trainer(g, zl_sgd()),
      class = "zulm_unsupported_backward"
    )
    expect_match(err$op, op)
    expect_true(is.call(err$call))
    err
  }
  err <- refuse(function(w) zl_gelu(w), "GELU")
  expect_identical(err$call[[1]], quote(zl_gelu))
  expect_no_error(zl_trainer(
    zl_graph(function(x) list(loss = zl_sum(zl_gelu(zl_param_tensor(p, "w"), "tanh") * x$x)), p, list(x = c(4, 3)), loss = "loss"),
    zl_sgd()
  ))
  refuse(function(w) zl_sigmoid(w), "SIGMOID")
  refuse(function(w) zl_clamp(w, -1, 1), "CLAMP")
  refuse(function(w) zl_cumsum(w), "CUMSUM")
  refuse(function(w) zl_view(zl_pad(w, 1), c(4, 3)), "PAD")
  refuse(function(w) zl_cast(zl_cast(w, "f16"), "f32"), "CPY")
})

test_that("a view's gradient at an offset of 2^30 bytes is refused, and one below it is not (#52)", {
  # ggml_acc(), a view's backward, asserts an offset under 2^30 bytes. The
  # viewed tensor is a repeat of one parameter value, 2^28 + 1 floats: its
  # gigabyte is reserved when the graph is built but never written, since
  # neither graph is run.
  skip_on_cran()
  p <- zl_params()
  zl_param(p, "w", 1)
  at <- function(offset) {
    zl_graph(
      function(x) {
        big <- zlm_repeat(zl_param_tensor(p, "w"), 2^28 + 1)
        list(loss = zl_sum(zl_view(big, 1, offset = offset) * x$x))
      },
      p,
      list(x = 1),
      loss = "loss"
    )
  }
  err <- expect_error(
    zl_trainer(at(2^28), zl_sgd()),
    class = "zulm_unsupported_backward"
  )
  expect_identical(err$op, "VIEW")
  expect_s3_class(zl_trainer(at(2^28 - 1), zl_sgd()), "zl_trainer")
})

test_that("training graphs past ggml-opt's 2048 nodes are refused, and one at it trains (#56)", {
  # ggml-opt copies the graph of each step into a context of 2048 tensors,
  # one per node and leaf. With 405 products by w, `extra` products of a
  # constant branch by 2 take the training graph from 2048 to 2049 (found
  # by search, and 2049 aborts the process without the check).
  make <- function(chain, extra) {
    p <- zl_params()
    zl_param(p, "w", 1, init = zl_init_ones())
    zl_graph(
      function(x) {
        h <- x$x
        for (i in seq_len(chain)) {
          h <- h * zl_param_tensor(p, "w")
        }
        u <- x$x
        for (i in seq_len(extra)) {
          u <- u * 2
        }
        list(loss = zl_sum(h * u))
      },
      p,
      list(x = 2),
      loss = "loss"
    )
  }
  tr <- zl_trainer(make(405, 5), zl_sgd(lr = 1e-3))
  expect_true(is.finite(zl_step(tr, list(x = c(1, 1)))))
  err <- expect_error(
    zl_trainer(make(405, 6), zl_sgd(lr = 1e-3)),
    class = "zulm_invalid_argument"
  )
  expect_identical(err$nodes, 2049L)
  expect_identical(err$limit, 2048L)
  # far over: a forward graph of more than 2048 nodes
  err <- expect_error(
    zl_trainer(make(2100, 0), zl_adamw()),
    class = "zulm_invalid_argument"
  )
  expect_gt(err$nodes, 2048L)
})

test_that("a weight broadcast over b's fourth dimension is refused", {
  p <- zl_params()
  zl_param(p, "a", c(4, 3, 2))
  g <- zl_graph(
    function(x) list(loss = zl_sum(zl_crossprod(zl_param_tensor(p, "a"), x$b))),
    p,
    list(b = c(4, 5, 2, 3)),
    loss = "loss"
  )
  err <- expect_error(
    zl_trainer(g, zl_sgd()),
    class = "zulm_unsupported_backward"
  )
  expect_match(err$op, "MUL_MAT")
})

test_that("a mask on a gradient path and half-precision parameters are refused", {
  p <- zl_params()
  zl_param(p, "w", c(4, 3))
  zl_param(p, "h", c(4, 3), type = "f16")
  g <- zl_graph(
    function(x) list(loss = zl_sum(zl_softmax(x$s, zl_param_tensor(p, "w")))),
    p,
    list(s = c(4, 3)),
    loss = "loss"
  )
  expect_error(zl_trainer(g, zl_sgd()), class = "zulm_unsupported_backward")
  g2 <- zl_graph(
    function(x) list(loss = zl_sum(zl_crossprod(zl_param_tensor(p, "h"), x$x))),
    p,
    list(x = c(4, 2)),
    loss = "loss"
  )
  expect_error(zl_trainer(g2, zl_sgd()), class = "zulm_type_error")
})

test_that("trainer arguments are checked", {
  p <- zl_params()
  zl_param(p, "w", c(3, 1))
  g <- linear_graph(p)
  expect_error(zl_trainer(g, "adam"), class = "zulm_invalid_argument")
  expect_error(
    zl_trainer(g, zl_sgd(), accumulate = 0),
    class = "zulm_invalid_argument"
  )
  expect_error(
    zl_trainer(g, zl_sgd(), clip_norm = -1),
    class = "zulm_invalid_argument"
  )
  expect_error(
    zl_trainer(zl_graph(function(x) x$a + 1, p, list(a = 2)), zl_sgd()),
    class = "zulm_invalid_argument"
  )
  expect_error(zl_adamw(lr = 0), class = "zulm_invalid_argument")
  expect_error(zl_adamw(beta1 = 1.5), class = "zulm_invalid_argument")
  expect_error(zl_sgd(weight_decay = 2), class = "zulm_invalid_argument")
  q <- zl_params()
  zl_param(q, "unused", 2)
  gq <- zl_graph(
    function(x) list(loss = zl_sum(x$a)),
    q,
    list(a = 2),
    loss = "loss"
  )
  expect_error(zl_trainer(gq, zl_sgd()), class = "zulm_invalid_argument")
  tr <- zl_trainer(g, zl_sgd())
  expect_error(
    zl_step(tr, list(x = matrix(0, 3, 8))),
    class = "zulm_invalid_argument"
  )
  expect_error(
    zl_step(tr, linear_data(), lr = -1),
    class = "zulm_invalid_argument"
  )
  expect_error(zl_grad(tr, "nope"), class = "zulm_invalid_argument")
  expect_output(print(tr), "zl_trainer")
  expect_output(print(zl_adamw()), "AdamW")
})

test_that("the P1 and P2 cases train", {
  # P1 (MEAN backward) is upstream from ggml 1.0.0; its case still trains.
  # test-vendor.R pins the patch set.
  withr::local_seed(55)
  # P1: ggml_mean() whose input has a second consumer (a LayerNorm written
  # with ggml_mean aborted in ggml_opt_init before the patch)
  p <- zl_params()
  zl_param(p, "w", c(4, 3), init = zl_init_uniform(1))
  g <- zl_graph(
    function(x) {
      w <- zl_param_tensor(p, "w")
      m <- zulm:::zlm_op("unchecked:mean", zulm:::zlm_as_tensor(w), rank = 2L)
      list(loss = zl_sum(zl_sqr(w - m) * x$x))
    },
    p,
    list(x = c(4, 3)),
    loss = "loss"
  )
  tr <- zl_trainer(g, zl_sgd(lr = 0.1))
  expect_true(is.finite(zl_step(tr, list(x = matrix(1, 4, 3)))))
  # P2: a 4 x 3 minus a 1 x 3, with a gradient on the broadcast operand
  q <- zl_params()
  zl_param(q, "a", c(4, 3), init = zl_init_uniform(1))
  zl_param(q, "b", c(1, 3), init = zl_init_uniform(1))
  g2 <- zl_graph(
    function(x) {
      d <- zulm:::zlm_op(
        "unchecked:sub_raw",
        zulm:::zlm_as_tensor(zl_param_tensor(q, "a")),
        zulm:::zlm_as_tensor(zl_param_tensor(q, "b"))
      )
      list(loss = zl_sum(zl_sqr(d) * x$x))
    },
    q,
    list(x = c(4, 3)),
    loss = "loss"
  )
  tr2 <- zl_trainer(g2, zl_sgd(lr = 0.1))
  expect_true(is.finite(zl_step(tr2, list(x = matrix(1, 4, 3)))))
  zulm:::zlm_write_inputs(g2, list(x = matrix(1, 4, 3)))
  a <- zl_param_get(q, "a")
  b <- zl_param_get(q, "b")
  expect_equal(
    as.vector(zl_grad(tr2, "b")),
    -2 * colSums(sweep(a, 2, b)),
    tolerance = 1e-5
  )
})

test_that("a step through a transposed or permuted parameter updates the right elements", {
  withr::local_seed(56)
  for (perm in list(NULL, c(2, 1, 3))) {
    p <- zl_params()
    if (is.null(perm)) {
      zl_param(p, "w", c(3, 2), init = zl_init_uniform(1))
      use <- function(w) zl_t(w)
      wd <- c(2, 3)
    } else {
      zl_param(p, "w", c(3, 2, 2), init = zl_init_uniform(1))
      use <- function(w) zl_permute(w, perm)
      wd <- c(2, 3, 2)
    }
    g <- zl_graph(
      function(x) list(loss = zl_sum(use(zl_param_tensor(p, "w")) * x$x)),
      p,
      list(x = wd),
      loss = "loss"
    )
    tr <- zl_trainer(g, zl_sgd(lr = 0.5))
    x <- rand_array(wd)
    zulm:::zlm_write_inputs(g, list(x = x))
    gr <- zl_grad(tr, "w")
    expect_equal(
      gr,
      if (is.null(perm)) t(x) else aperm(x, perm),
      tolerance = 1e-6
    )
    w0 <- zl_param_get(p, "w")
    zl_step(tr, list(x = x))
    expect_equal(zl_param_get(p, "w"), w0 - 0.5 * gr, tolerance = 1e-6)
  }
})

test_that("training is bit-identical at one, two and four threads", {
  withr::local_seed(57)
  x <- rand_array(c(16, 32))
  y <- matrix(f32(rnorm(32)), 1, 32)
  w1 <- rand_array(c(16, 24), -0.3, 0.3)
  w2 <- rand_array(c(24, 1), -0.3, 0.3)
  run <- function(threads) {
    local_threads(threads)
    p <- zl_params()
    zl_param(p, "w1", c(16, 24), init = zl_init_zeros())
    zl_param(p, "w2", c(24, 1), init = zl_init_zeros())
    zl_param_set(p, "w1", w1)
    zl_param_set(p, "w2", w2)
    g <- zl_graph(
      function(x) {
        h <- zl_silu(zl_crossprod(zl_param_tensor(p, "w1"), x$x))
        list(loss = zl_mse(zl_crossprod(zl_param_tensor(p, "w2"), h), x$y))
      },
      p,
      list(x = c(16, 32), y = c(1, 32)),
      loss = "loss"
    )
    tr <- zl_trainer(g, zl_adamw(lr = 1e-2), clip_norm = 1)
    losses <- vapply(
      1:20,
      function(i) zl_step(tr, list(x = x, y = y)),
      numeric(1)
    )
    list(
      losses = losses,
      w1 = zl_param_get(p, "w1"),
      w2 = zl_param_get(p, "w2")
    )
  }
  one <- run(1L)
  expect_lt(one$losses[20], one$losses[1])
  expect_identical(run(2L), one)
  expect_identical(run(4L), one)
})

test_that("unreferenced graphs and trainers are collected before memory piles up", {
  zlm_call <- getFromNamespace("zlm_call", "zulm")
  p <- zl_params()
  zl_param(p, "w", c(3, 3))
  make <- function() {
    g <- zl_graph(
      function(x) {
        list(loss = zl_sum(zl_crossprod(zl_param_tensor(p, "w"), x$x)))
      },
      p,
      list(x = c(3, 2)),
      loss = "loss"
    )
    zl_trainer(g, zl_sgd())
  }
  invisible(gc())
  # the collection floor starts from this collection, not from an earlier
  # test's larger objects
  zlm_env <- getFromNamespace(".zlm", "zulm")
  zlm_env$live_after_gc <- zlm_call("zlm_live_bytes")
  base <- zlm_call("zlm_live_bytes")
  peak <- base
  for (i in 1:150) {
    tr <- make()
    peak <- max(peak, zlm_call("zlm_live_bytes"))
  }
  # 150 graphs and trainers hold over 300 MB when nothing collects them
  expect_lt(peak - base, 300 * 2^20)
  rm(tr)
  invisible(gc())
  expect_lt(zlm_call("zlm_live_bytes"), base + 1)
})

test_that("graphs grow their contexts as they need, and still name their calls", {
  # contexts start small and double; 1 500 operations take several
  p <- zl_params()
  zl_param(p, "w", 3, init = zl_init_ones())
  g <- zl_graph(
    function(x) {
      h <- x$x
      for (i in 1:1500) {
        h <- h * 0.999 + 0.001
      }
      list(
        out = h,
        loss = zl_sum(zl_clamp(zl_param_tensor(p, "w") * h, -10, 10))
      )
    },
    p,
    list(x = 3),
    loss = "loss"
  )
  x <- c(1, 2, 3)
  want <- x
  for (i in 1:1500) {
    want <- f32(f32(want * f32(0.999)) + f32(0.001))
  }
  expect_equal(zl_forward(g, list(x = x))$out, want, tolerance = 1e-5)
  # the refused operation was made after the contexts grew
  err <- expect_error(
    zl_trainer(g, zl_sgd()),
    class = "zulm_unsupported_backward"
  )
  expect_match(deparse(err$call), "zl_clamp")
})

test_that("training resumed from zl_trainer_save() equals training never interrupted (§15 criterion 13)", {
  # one thread here; two in test-acceptance.R, as valgrind serialises the
  # pool's threads and their barriers outlast its job (roadmap, Stage 16)
  expect_flow_resumes(threads = 1L, size = list(dim = 16L, n = 8L, b = 2L))
})

test_that("a trainer resumed from zl_save() alone differs after one step", {
  batches <- lapply(1:81, synth_batch, n = 8L, b = 2L)
  size <- list(dim = 16L, n = 8L, b = 2L)
  path <- withr::local_tempfile(fileext = ".gguf")
  new <- function() do.call(flow_trainer, c(list(zl_adamw(lr = 1e-3)), size))
  whole <- new()
  flow_steps(whole$tr, batches, 1:81, 1L)
  first <- new()
  flow_steps(first$tr, batches, 1:80, 1L)
  zl_save(first$p, path)
  saved <- zl_load(path)
  second <- new()
  for (nm in zl_param_names(saved)) {
    zl_param_set(second$p, nm, zl_param_get(saved, nm))
  }
  expect_identical(flow_params(second$p), flow_params(first$p))
  flow_steps(second$tr, batches, 81L, 1L)
  expect_false(identical(flow_params(second$p), flow_params(whole$p)))
})

test_that("AdamW's moments read through P12 match an R AdamW for three steps", {
  lr <- 0.1
  beta1 <- 0.9
  beta2 <- 0.999
  eps <- 1e-8
  wd <- 0.01
  m2 <- two_param_trainer(zl_adamw(
    lr = lr,
    beta1 = beta1,
    beta2 = beta2,
    eps = eps,
    weight_decay = wd
  ))
  state <- function(name) zlm_call("zlm_trainer_opt_state", m2$tr$ptr, name)
  expect_identical(state("w")[[3L]], 1)
  expect_identical(state("w")[1:2], list(c(0, 0, 0), c(0, 0, 0)))
  # the oracle: AdamW as ggml computes it, in double precision from the
  # f32 settings ggml reads
  lr <- f32(lr)
  beta1 <- f32(beta1)
  beta2 <- f32(beta2)
  eps <- f32(eps)
  wd <- f32(wd)
  w <- as.vector(zl_param_get(m2$p, "w"))
  b <- as.vector(zl_param_get(m2$p, "b"))
  m <- list(w = 0, b = 0)
  v <- list(w = 0, b = 0)
  for (k in 1:3) {
    d <- two_param_data(k)
    r <- as.vector(crossprod(w, d$x)) + b - as.vector(d$y)
    g <- list(w = as.vector(2 / 8 * d$x %*% r), b = 2 / 8 * sum(r))
    b1h <- 1 / (1 - beta1^k)
    b2h <- 1 / (1 - beta2^k)
    for (nm in c("w", "b")) {
      m[[nm]] <- beta1 * m[[nm]] + (1 - beta1) * g[[nm]]
      v[[nm]] <- beta2 * v[[nm]] + (1 - beta2) * g[[nm]]^2
    }
    w <- w * (1 - lr * wd) - lr * (m$w * b1h) / (sqrt(v$w * b2h) + eps)
    b <- b * (1 - lr * wd) - lr * (m$b * b1h) / (sqrt(v$b * b2h) + eps)
    zl_step(m2$tr, d)
    for (nm in c("w", "b")) {
      s <- state(nm)
      expect_equal(
        s[[1L]],
        m[[nm]],
        tolerance = 1e-5,
        label = sprintf("m of %s at step %d", nm, k)
      )
      expect_equal(
        s[[2L]],
        v[[nm]],
        tolerance = 1e-5,
        label = sprintf("v of %s at step %d", nm, k)
      )
      expect_identical(s[[3L]], k + 1)
    }
  }
  # b passes near 0, so compare both on w's scale
  expect_equal(
    c(as.vector(zl_param_get(m2$p, "w")), zl_param_get(m2$p, "b")),
    c(w, b),
    tolerance = 1e-5
  )
  # SGD keeps no moments
  s <- two_param_trainer(zl_sgd(lr = 0.1))
  expect_null(zlm_call("zlm_trainer_opt_state", s$tr$ptr, "w")[[1L]])
})

test_that("zl_trainer_load() refuses a file that does not match the trainer", {
  path <- withr::local_tempfile(fileext = ".gguf")
  a <- two_param_trainer(zl_adamw(lr = 0.1), accumulate = 2L)
  for (k in 1:2) {
    zl_step(a$tr, two_param_data(k))
  }
  zl_trainer_save(a$tr, path)
  # names
  other <- two_param_trainer(
    zl_adamw(lr = 0.1),
    accumulate = 2L,
    names = c("w", "bias")
  )
  expect_error(zl_trainer_load(other$tr, path), class = "zulm_invalid_argument")
  # shapes
  other <- two_param_trainer(
    zl_adamw(lr = 0.1),
    accumulate = 2L,
    w_dim = c(1, 3)
  )
  expect_error(zl_trainer_load(other$tr, path), class = "zulm_shape_error")
  # the optimiser
  other <- two_param_trainer(zl_sgd(lr = 0.1), accumulate = 2L)
  expect_error(zl_trainer_load(other$tr, path), class = "zulm_invalid_argument")
  # accumulate
  other <- two_param_trainer(zl_adamw(lr = 0.1), accumulate = 1L)
  expect_error(zl_trainer_load(other$tr, path), class = "zulm_invalid_argument")
  # a parameter the file has and the trainer's store lacks
  other <- two_param_trainer(zl_adamw(lr = 0.1), accumulate = 2L)
  zl_param(other$p, "extra", 2)
  expect_error(zl_trainer_load(other$tr, path), class = "zulm_invalid_argument")
  # the same trainer, built again, loads it
  same <- two_param_trainer(zl_adamw(lr = 0.1), accumulate = 2L)
  expect_identical(zl_trainer_load(same$tr, path), same$tr)
  expect_identical(zl_param_get(same$p, "w"), zl_param_get(a$p, "w"))
})

test_that("a trainer is saved and loaded only between updates", {
  path <- withr::local_tempfile(fileext = ".gguf")
  a <- two_param_trainer(zl_adamw(lr = 0.1), accumulate = 4L)
  zl_trainer_save(a$tr, path)
  for (k in 1:3) {
    zl_step(a$tr, two_param_data(k))
    expect_error(zl_trainer_save(a$tr, path), class = "zulm_invalid_argument")
    expect_error(zl_trainer_load(a$tr, path), class = "zulm_invalid_argument")
  }
  zl_step(a$tr, two_param_data(4))
  expect_identical(zl_trainer_save(a$tr, path), path)
  # zl_reset() does not restart ggml-opt's accumulation period
  b <- two_param_trainer(zl_sgd(lr = 0.1), accumulate = 2L)
  zl_step(b$tr, two_param_data(1))
  zl_reset(b$tr)
  expect_error(zl_trainer_save(b$tr, path), class = "zulm_invalid_argument")
})

test_that("trainer-state arguments and parameter names are checked", {
  path <- withr::local_tempfile(fileext = ".gguf")
  a <- two_param_trainer(zl_sgd(lr = 0.1))
  expect_error(zl_trainer_save(a, path), class = "zulm_invalid_argument")
  expect_error(
    zl_trainer_save(a$tr, NA_character_),
    class = "zulm_invalid_argument"
  )
  expect_error(
    zl_trainer_save(a$tr, c(path, path)),
    class = "zulm_invalid_argument"
  )
  expect_error(zl_trainer_load(a$tr, 1), class = "zulm_invalid_argument")
  expect_error(
    zl_trainer_load(a$tr, file.path(tempdir(), "no-such-file.gguf")),
    class = "zulm_file_error"
  )
  expect_error(zl_trainer_load(a$tr, tempdir()), class = "zulm_file_error")
  # a parameter file is not a trainer-state file
  zl_save(a$p, path)
  expect_error(zl_trainer_load(a$tr, path), class = "zulm_file_error")
  # moment names are "zulm.opt.m." and the parameter's: 52 bytes fit
  for (len in c(51L, 52L, 53L)) {
    nm <- strrep("w", len)
    t <- two_param_trainer(zl_sgd(lr = 0.1), names = c(nm, "b"))
    if (len <= 52L) {
      expect_identical(zl_trainer_save(t$tr, path), path)
      expect_identical(zl_trainer_load(t$tr, path), t$tr)
    } else {
      expect_error(zl_trainer_save(t$tr, path), class = "zulm_invalid_argument")
      expect_error(zl_trainer_load(t$tr, path), class = "zulm_invalid_argument")
    }
  }
  t <- two_param_trainer(zl_sgd(lr = 0.1), names = c("zulm.opt.m.w", "b"))
  expect_error(zl_trainer_save(t$tr, path), class = "zulm_invalid_argument")
})

test_that("trainer state needs patch P12", {
  local_mocked_bindings(zlm_has_patch = function(file) FALSE)
  path <- withr::local_tempfile(fileext = ".gguf")
  a <- two_param_trainer(zl_sgd(lr = 0.1))
  expect_error(zl_trainer_save(a$tr, path), class = "zulm_invalid_argument")
  expect_error(zl_trainer_load(a$tr, path), class = "zulm_invalid_argument")
  expect_false(file.exists(path))
})

test_that("a trainer from another variant is stale", {
  usable <- zulm_info()$variants_usable
  skip_if(length(usable) < 2L, "one usable variant")
  withr::defer(zulm:::zlm_load_variant(NULL))
  path <- withr::local_tempfile(fileext = ".gguf")
  a <- two_param_trainer(zl_sgd(lr = 0.1))
  zl_trainer_save(a$tr, path)
  zulm:::zlm_load_variant(setdiff(usable, zulm_info()$variant)[[1L]])
  expect_error(zl_trainer_save(a$tr, path), class = "zulm_stale_error")
  expect_error(zl_trainer_load(a$tr, path), class = "zulm_stale_error")
})

test_that("a failed allocation in a trainer is zulm_memory_error (#55)", {
  skip_if_leak_checked()
  withr::local_seed(55)
  d <- linear_data()
  # a fresh store and trainer per run: a step changes the parameters
  run <- function() {
    p <- zl_params()
    zl_param(p, "w", c(3, 1), init = zl_init_zeros())
    tr <- zl_trainer(linear_graph(p), zl_adamw(lr = 0.05))
    l1 <- zl_step(tr, d)
    l2 <- zl_step(tr, d)
    list(loss = c(l1, l2), grad = zl_grad(tr, "w"))
  }
  want <- run()
  raised <- sweep_allocs(run, function(out) expect_identical(out, want))
  expect_gt(raised, 0L)
  expect_identical(run(), want)
})

test_that("a trainer whose step ran out of memory is stale (#55)", {
  skip_if_leak_checked()
  withr::local_seed(56)
  d <- linear_data()
  p <- zl_params()
  zl_param(p, "w", c(3, 1), init = zl_init_zeros())
  g <- linear_graph(p)
  tr <- zl_trainer(g, zl_sgd(lr = 0.1))
  zlm_call("zlm_alloc_fail_", 1)
  expect_error(zl_step(tr, d), class = "zulm_memory_error")
  zlm_call("zlm_alloc_fail_", 0)
  expect_error(zl_step(tr, d), class = "zulm_stale_error")
  expect_error(zl_reset(tr), class = "zulm_stale_error")
  # gradients are computed on the graph, which is intact
  expect_length(zl_grad(tr, "w"), 3L)
  # the graph and its store go on: another trainer trains them
  tr2 <- zl_trainer(g, zl_sgd(lr = 0.1))
  expect_true(is.finite(zl_step(tr2, d)))
  rm(tr)
  gc()
})

test_that("a failed allocation saving or loading a trainer is zulm_memory_error (#55)", {
  skip_if_leak_checked()
  withr::local_seed(57)
  a <- two_param_trainer(zl_adamw(lr = 0.05))
  d <- linear_data()
  zl_step(a$tr, d)
  path <- withr::local_tempfile(fileext = ".gguf")
  zl_trainer_save(a$tr, path)
  want <- readBin(path, "raw", file.size(path))
  raised <- sweep_allocs(
    function() {
      out <- withr::local_tempfile(fileext = ".gguf")
      zl_trainer_save(a$tr, out)
      readBin(out, "raw", file.size(out))
    },
    function(bytes) expect_identical(bytes, want)
  )
  expect_gt(raised, 0L)
  b <- two_param_trainer(zl_adamw(lr = 0.05))
  raised <- sweep_allocs(function() zl_trainer_load(b$tr, path))
  expect_gt(raised, 0L)
  zl_trainer_load(b$tr, path)
  expect_identical(zl_param_get(b$p, "w"), zl_param_get(a$p, "w"))
  expect_identical(zl_step(b$tr, d), zl_step(a$tr, d))
})

test_that("AdamW's betas lie in [0, 1 - 2^-24], and the bound trains finite (#71)", {
  bad <- list(
    list(beta1 = 1),
    list(beta2 = 1),
    list(beta1 = 1.5),
    list(beta2 = 1 - 1e-9)
  )
  for (b in bad) {
    expect_error(do.call(zl_adamw, b), class = "zulm_invalid_argument")
  }
  withr::local_seed(71)
  for (b in c(0, 1 - 2^-24)) {
    p <- zl_params()
    zl_param(p, "w", c(3, 1), init = zl_init_zeros())
    tr <- zl_trainer(linear_graph(p), zl_adamw(beta1 = b, beta2 = b))
    zl_step(tr, linear_data())
    expect_true(all(is.finite(zl_param_get(p, "w"))))
  }
})
