# Central finite differences against ggml's gradients for every operation
# and composition with a backward pass (design §11; Stage 4 exit criterion).

test_that("arithmetic gradients agree, with broadcasts either way", {
  withr::local_seed(40)
  for (rep in 1:6) {
    da <- rand_dims(sample(1:3, 1), 4)
    db <- bcast_dims(da)
    if (rep %% 2 == 0) {
      tmp <- da
      da <- db
      db <- tmp
    }
    a <- rand_array(da, 0.5, 2)
    b <- rand_array(db, 0.5, 2)
    grad_check(function(x, p) zl_param_tensor(p, "a") + zl_param_tensor(p, "b"), list(a = a, b = b))
    grad_check(function(x, p) zl_param_tensor(p, "a") - zl_param_tensor(p, "b"), list(a = a, b = b))
    grad_check(function(x, p) zl_param_tensor(p, "a") * zl_param_tensor(p, "b"), list(a = a, b = b))
    grad_check(function(x, p) zl_param_tensor(p, "a") / zl_param_tensor(p, "b"), list(a = a, b = b))
  }
})

test_that("scales, constants and negation have gradients", {
  withr::local_seed(41)
  a <- rand_array(c(3, 2), 0.5, 2)
  grad_check(function(x, p) {
    w <- zl_param_tensor(p, "a")
    list2 <- 2 * w + 1
    3 / w - list2 * 0.5 + zl_scale(-w, 1.5) - (w - 4)
  }, list(a = a))
})

test_that("reductions and elementwise functions have gradients", {
  withr::local_seed(42)
  a <- rand_array(c(4, 3), 0.3, 1.5)
  s <- rand_array(c(4, 3), -1.5, 1.5)
  fs <- list(
    sum = function(w) zl_sum(w), rows = function(w) zl_sum_rows(w), mean = function(w) zl_mean_rows(w),
    sqr = zl_sqr, sqrt = zl_sqrt, log = zl_log, exp = zl_exp, sin = zl_sin, cos = zl_cos
  )
  for (nm in names(fs)) {
    f <- fs[[nm]]
    grad_check(function(x, p) f(zl_param_tensor(p, "a")), list(a = a))
  }
  for (f in list(zl_abs, zl_relu, zl_silu, zl_softplus)) {
    grad_check(function(x, p) f(zl_param_tensor(p, "s")), list(s = s))
  }
  grad_check(function(x, p) zl_swiglu(zl_param_tensor(p, "g"), zl_param_tensor(p, "u")),
             list(g = s, u = a))
})

test_that("tanh has a gradient", {
  # TANH has a backward pass from ggml 1.1.1
  withr::local_seed(46)
  s <- rand_array(c(4, 3, 2), -1.5, 1.5)
  grad_check(function(x, p) zl_tanh(zl_param_tensor(p, "s")), list(s = s))
  # a permuted gradient reaches it with dense rows
  grad_check(function(x, p) zl_permute(zl_tanh(zl_param_tensor(p, "s")), c(1, 3, 2)) * 1, list(s = s))
})

test_that("GELU's tanh form has a gradient, also far from zero", {
  withr::local_seed(48)
  f <- function(x, p) zl_gelu(zl_param_tensor(p, "s"), "tanh")
  grad_check(f, list(s = rand_array(c(4, 3), -2.5, 2.5)))
  p <- zl_params()
  zl_param(p, "s", 4)
  zl_param_set(p, "s", c(-1e15, -40, 40, 1e15))
  g <- zl_graph(function(x) list(y = f(x, p), loss = zl_sum(f(x, p) * x$w)), p, list(w = 4), loss = "loss")
  tr <- zl_trainer(g, zl_sgd())
  one <- list(w = rep(1, 4))
  expect_identical(zl_forward(g, one)$y, f32(c(0, 0, 40, 1e15)))
  expect_identical(zl_grad(tr, "s"), c(0, 0, 1, 1))
})

test_that("concat has a gradient along every axis, with unequal lengths", {
  # CONCAT has a backward pass from ggml 1.2.0
  withr::local_seed(47)
  base <- c(3, 2, 2, 2)
  for (axis in 1:4) {
    da <- base
    db <- base
    db[axis] <- base[axis] + 1
    a <- rand_array(da)
    b <- rand_array(db)
    grad_check(function(x, p) zl_concat(zl_param_tensor(p, "a"), zl_param_tensor(p, "b"), axis),
               list(a = a, b = b))
    # one operand a parameter, the other an input
    grad_check(function(x, p) zl_concat(x$a, zl_param_tensor(p, "b"), axis),
               list(b = b), list(a = da), list(a = a))
  }
  # the same tensor on both sides, a permuted operand, and a permuted
  # gradient with dense rows arriving at the join
  a <- rand_array(c(3, 2))
  grad_check(function(x, p) zl_concat(zl_param_tensor(p, "a"), zl_param_tensor(p, "a"), 2), list(a = a))
  grad_check(function(x, p) zl_concat(zl_t(zl_param_tensor(p, "a")), zl_param_tensor(p, "b"), 1),
             list(a = a, b = rand_array(c(4, 3))))
  a3 <- rand_array(c(3, 2, 2))
  for (axis in 1:3) {
    db <- c(3, 2, 2)
    db[axis] <- 1
    grad_check(function(x, p) {
      zl_permute(zl_concat(zl_param_tensor(p, "a"), zl_param_tensor(p, "b"), axis), c(1, 3, 2)) * 1
    }, list(a = a3, b = rand_array(db)))
  }
})

test_that("concat refuses a gradient whose rows are not dense", {
  # its backward views the gradient with the element size as first stride;
  # ggml asserts against a transposed one while building the graphs
  p <- zl_params()
  zl_param(p, "a", c(3, 2))
  zl_param(p, "b", c(4, 2))
  g <- zl_graph(
    function(x) list(loss = zl_sum(zl_t(zl_concat(zl_param_tensor(p, "a"), zl_param_tensor(p, "b"), 1)) * x$w)),
    p, list(w = c(2, 7)), loss = "loss"
  )
  err <- expect_error(zl_trainer(g, zl_sgd()), class = "zulm_unsupported_backward")
  expect_match(err$op, "CONCAT")
})

test_that("products and shapes have gradients", {
  withr::local_seed(43)
  # the weight broadcasts over the third dimension of b
  a <- rand_array(c(4, 3, 2))
  b <- rand_array(c(4, 5, 6))
  grad_check(function(x, p) zl_crossprod(zl_param_tensor(p, "a"), zl_param_tensor(p, "b")), list(a = a, b = b))
  grad_check(function(x, p) zl_crossprod(zl_param_tensor(p, "a"), zl_param_tensor(p, "b")),
             list(a = rand_array(c(4, 3, 2, 3)), b = rand_array(c(4, 5, 2, 3))))
  grad_check(function(x, p) zl_crossprod(zl_param_tensor(p, "w"), x$x),
             list(w = rand_array(c(4, 3))), list(x = c(4, 6)), list(x = rand_array(c(4, 6))))
  x <- rand_array(c(2, 3, 4))
  grad_check(function(x, p) {
    w <- zl_param_tensor(p, "x")
    zl_reshape(w, c(6, 4)) * 2
  }, list(x = x))
  grad_check(function(x, p) zl_permute(zl_param_tensor(p, "x"), c(3, 1, 2)) * 1, list(x = x))
  grad_check(function(x, p) zl_t(zl_reshape(zl_param_tensor(p, "x"), c(6, 4))), list(x = x))
  grad_check(function(x, p) zl_cont(zl_permute(zl_param_tensor(p, "x"), c(2, 1, 3))), list(x = x))
  grad_check(function(x, p) zl_view(zl_param_tensor(p, "x"), c(3, 2), offset = 5) * 1, list(x = x))
  tab <- rand_array(c(3, 5))
  grad_check(function(x, p) zl_get_rows(zl_param_tensor(p, "t"), x$i),
             list(t = tab), list(i = zl_int(4)), list(i = c(4L, 0L, 2L, 4L)))
})

test_that("attention pieces and norms have gradients", {
  withr::local_seed(44)
  s <- rand_array(c(5, 4, 2))
  mask <- array(0, c(5, 4))
  mask[5, ] <- -Inf
  grad_check(function(x, p) zl_softmax(zl_param_tensor(p, "s"), x$m, scale = 0.7),
             list(s = s), list(m = c(5, 4)), list(m = mask))
  sq <- rand_array(c(4, 4, 2))
  grad_check(function(x, p) zl_softmax(zl_causal_mask(zl_param_tensor(p, "s"))), list(s = sq))
  # non-square scores are split and joined with CONCAT
  grad_check(function(x, p) zl_softmax(zl_causal_mask(zl_param_tensor(p, "s"))), list(s = rand_array(c(5, 3, 2))))
  grad_check(function(x, p) zl_softmax(zl_causal_mask(zl_param_tensor(p, "s"))), list(s = rand_array(c(3, 5, 2))))
  # TRI has a backward pass from ggml 1.0.0
  grad_check(function(x, p) zl_tri(zl_param_tensor(p, "s")), list(s = sq))
  q <- rand_array(c(8, 2, 3, 1))
  for (mode in c("interleaved", "half")) {
    for (n_dims in c(8, 4)) {
      grad_check(function(x, p) zl_rope(zl_param_tensor(p, "q"), x$pos, n_dims, base = 100, mode = mode),
                 list(q = q), list(pos = zl_int(3)), list(pos = c(0L, 2L, 5L)))
    }
  }
  n <- rand_array(c(6, 3))
  grad_check(function(x, p) zl_rms_norm(zl_param_tensor(p, "n")), list(n = n))
  grad_check(function(x, p) zl_layer_norm(zl_param_tensor(p, "n")), list(n = n))
})

test_that("losses and zl_where() have gradients", {
  withr::local_seed(45)
  logits <- rand_array(c(5, 3))
  prob <- softmax_cols(rand_array(c(5, 3)))
  grad_check(function(x, p) zl_cross_entropy(zl_param_tensor(p, "l"), x$p),
             list(l = logits), list(p = c(5, 3)), list(p = array(f32(prob), dim(prob))))
  pred <- rand_array(c(4, 2))
  target <- rand_array(c(4, 2))
  grad_check(function(x, p) zl_mse(zl_param_tensor(p, "a"), x$t), list(a = pred), list(t = c(4, 2)), list(t = target))
  grad_check(function(x, p) zl_mae(zl_param_tensor(p, "a"), x$t), list(a = pred), list(t = c(4, 2)), list(t = target))
  m <- matrix(rbinom(8, 1, 0.5), 4, 2)
  grad_check(function(x, p) zl_where(x$m, zl_param_tensor(p, "a"), zl_param_tensor(p, "b")),
             list(a = pred, b = target), list(m = c(4, 2)), list(m = m))
})

test_that("a matrix product's gradient has the same bits by tiles, by single rows and at any thread count (patch P13)", {
  withr::local_seed(46)
  old <- zl_threads()
  withr::defer(zl_threads(old))
  # the gradient of sum(t * crossprod(w, x)) by w is tcrossprod(x, t)
  gradient <- function(x, t) {
    p <- zl_params()
    zl_param(p, "w", c(nrow(x), nrow(t)))
    g <- zl_graph(function(i) list(loss = zl_sum(zl_crossprod(zl_param_tensor(p, "w"), i$x) * i$t)), p,
                  list(x = dim(x), t = dim(t)), loss = "loss")
    tr <- zl_trainer(g, zl_sgd(1))
    zl_forward(tr$graph, list(x = x, t = t))
    zl_grad(tr, "w")
  }
  # widths with and without a rest after whole vectors, more terms than a block of 32
  for (n in c(1, 21, 64, 83)) {
    x <- rand_array(c(n, 37))
    t <- rand_array(c(11, 37))
    zl_threads(1)
    whole <- gradient(x, t)
    expect_equal(whole, tcrossprod(x, t), tolerance = 1e-5)
    rows <- vapply(1:11, function(i) as.vector(gradient(x, t[i, , drop = FALSE])), numeric(n))
    expect_identical(as.vector(whole), as.vector(rows))
    for (threads in 2:3) {
      zl_threads(threads)
      expect_identical(gradient(x, t), whole)
    }
  }
})
