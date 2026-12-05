# The §1.1 model of the design and its synthetic data: a marked process of
# event kinds and seven-dimensional values, an encoder block, a kind head
# and a rectified-flow head. Used by test-acceptance.R and by
# tools/acceptance/arrow-duckdb.R.

synth_batch <- function(step, n = 64L, b = 16L) {
  withr::local_seed(1000L + step)
  # kinds follow a Markov chain; targets an AR(1) around a mean per kind
  m <- matrix(
    c(
      .85,
      .05,
      .05,
      .05,
      .10,
      .80,
      .05,
      .05,
      .05,
      .10,
      .80,
      .05,
      .05,
      .05,
      .10,
      .80
    ),
    4,
    byrow = TRUE
  )
  mu <- matrix(
    c(
      1,
      -1,
      0.5,
      0,
      2,
      -0.5,
      1,
      -1,
      1,
      0,
      -1,
      0.5,
      1,
      0,
      0.5,
      -1,
      2,
      0,
      1,
      -1,
      0,
      1,
      -1,
      1,
      0,
      -1,
      0.5,
      2
    ),
    7,
    4
  )
  kinds <- matrix(0L, n + 1L, b)
  y <- array(0, c(7, n + 1L, b))
  for (j in seq_len(b)) {
    k <- sample.int(4L, 1L)
    prev <- rep(0, 7)
    for (t in seq_len(n + 1L)) {
      k <- sample.int(4L, 1L, prob = m[k, ])
      prev <- 3 * mu[, k] + 0.5 * prev + 0.1 * rnorm(7)
      kinds[t, j] <- k - 1L
      y[, t, j] <- prev
    }
  }
  hist <- seq_len(n)
  nxt <- hist + 1L
  feat <- array(0, c(8, n, b))
  for (j in seq_len(b)) {
    feat[cbind(kinds[hist, j] + 1L, hist, j)] <- 1
    feat[5:8, , j] <- y[1:4, hist, j]
  }
  kind <- kinds[nxt, , drop = FALSE]
  list(
    feat = feat,
    kind = kind,
    kind_prob = array(diag(4)[, kind + 1L], c(4, n, b)),
    t = array(runif(n * b), c(1, n, b)),
    y = y[, nxt, , drop = FALSE]
  )
}

flow_model <- function(dim = 64L) {
  p <- zl_params()
  m <- list(
    emb = zl_linear(p, "in", n_in = 8, n_out = dim),
    blk = zl_block(p, "enc1", dim = dim, heads = 4, causal = TRUE),
    ln = zl_norm(p, "enc.ln", dim),
    kh = zl_linear(p, "kind", dim, 4),
    ke = zl_embedding(p, "kind.emb", 4, dim),
    ada = zl_adaln(p, "flow.ada", dim = dim, cond_dim = dim),
    fin = zl_linear(p, "flow.in", 7, dim),
    fo = zl_linear(p, "flow.out", dim, 7),
    dim = dim
  )
  list(p = p, m = m)
}

velocity <- function(m, z, kind, x_t, t) {
  cond <- z + m$ke(kind) + zl_time_embedding(t, m$dim)
  m$fo(zl_silu(m$ada(zl_rms_norm(m$fin(x_t)), cond)))
}

# The §1.1 model's training graph on batches of `b` sequences of `n`
# events, and a trainer for it, built under zl_seed(2026) so that every
# call starts from the same parameters.
flow_trainer <- function(opt, accumulate = 1L, dim = 64L, n = 64L, b = 16L) {
  old <- zl_seed(2026)
  on.exit(zl_seed(old), add = TRUE)
  fm <- flow_model(dim)
  m <- fm$m
  build <- function(x) {
    z <- m$ln(m$blk(m$emb(x$feat)))
    ce <- zl_cross_entropy(m$kh(z), x$kind_prob)
    eps <- zl_noise_normal(c(7, n, b), "x0")
    x_t <- (1 - x$t) * eps + x$t * x$y
    v <- velocity(m, z, x$kind, x_t, x$t)
    list(loss = ce + zl_mse(v, x$y - eps), latent = z)
  }
  g <- zl_graph(
    build,
    fm$p,
    inputs = list(
      feat = c(8, n, b),
      kind = zl_int(n, b),
      kind_prob = c(4, n, b),
      t = c(1, n, b),
      y = c(7, n, b)
    ),
    loss = "loss"
  )
  list(p = fm$p, m = m, g = g, tr = zl_trainer(g, opt, accumulate = accumulate))
}

# Steps `tr` through batches[steps] under zl_seed(2026) at `threads`
# threads; the losses.
flow_steps <- function(tr, batches, steps, threads) {
  local_threads(threads)
  old <- zl_seed(2026)
  on.exit(zl_seed(old), add = TRUE)
  vapply(steps, function(i) zl_step(tr, batches[[i]]), numeric(1))
}

flow_params <- function(p) {
  lapply(stats::setNames(nm = zl_param_names(p)), function(nm) {
    zl_param_get(p, nm)
  })
}

# Trains the §1.1 model for 200 steps without a break, and for 80 steps,
# saved with zl_trainer_save(), loaded into a new trainer with
# zl_trainer_load() and trained for 120 more (design §15 criterion 13).
# The losses and final parameters of both, at `threads` threads; `size`
# holds flow_trainer()'s dim, n and b.
flow_resume <- function(
  opt,
  accumulate,
  threads,
  batches,
  path,
  size = list()
) {
  new <- function() do.call(flow_trainer, c(list(opt, accumulate), size))
  whole <- new()
  whole_losses <- flow_steps(whole$tr, batches, 1:200, threads)
  first <- new()
  losses <- flow_steps(first$tr, batches, 1:80, threads)
  zl_trainer_save(first$tr, path)
  second <- new()
  zl_trainer_load(second$tr, path)
  losses <- c(losses, flow_steps(second$tr, batches, 81:200, threads))
  list(
    whole = list(losses = whole_losses, params = flow_params(whole$p)),
    resumed = list(losses = losses, params = flow_params(second$p))
  )
}

# flow_resume() under AdamW and SGD with `accumulate` 1 and 4 at each
# thread count: the resumed run's losses and parameters are identical to
# the uninterrupted run's.
expect_flow_resumes <- function(threads, size) {
  batches <- lapply(1:200, function(i) {
    do.call(synth_batch, c(list(i), size[c("n", "b")]))
  })
  path <- withr::local_tempfile(fileext = ".gguf")
  for (opt in list(zl_adamw(lr = 1e-3), zl_sgd(lr = 1e-2))) {
    for (accumulate in c(1L, 4L)) {
      for (th in threads) {
        r <- flow_resume(opt, accumulate, th, batches, path, size = size)
        label <- sprintf(
          "%s, accumulate %d, %d threads",
          opt$type,
          accumulate,
          th
        )
        expect_identical(r$resumed$losses, r$whole$losses, label = label)
        expect_identical(r$resumed$params, r$whole$params, label = label)
      }
    }
  }
}
