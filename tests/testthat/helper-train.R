# Helpers of test-train.R.

linear_graph <- function(p, n = 8) {
  zl_graph(
    function(x) {
      list(
        pred = zl_crossprod(zl_param_tensor(p, "w"), x$x),
        loss = zl_mse(zl_crossprod(zl_param_tensor(p, "w"), x$x), x$y)
      )
    },
    p,
    inputs = list(x = c(3, n), y = c(1, n)),
    loss = "loss"
  )
}

linear_data <- function(n = 8) {
  x <- rand_array(c(3, n))
  list(x = x, y = matrix(f32(c(1, -2, 0.5) %*% x), 1, n))
}

# A model with two parameters, w (3 x 1) and b (1), and a trainer for it,
# from fixed starting values.
two_param_trainer <- function(
  opt,
  accumulate = 1L,
  names = c("w", "b"),
  w_dim = c(3, 1)
) {
  p <- zl_params()
  zl_param(p, names[[1]], w_dim, init = zl_init_zeros())
  zl_param(p, names[[2]], 1, init = zl_init_zeros())
  zl_param_set(
    p,
    names[[1]],
    array(f32(seq(0.5, -0.5, length.out = prod(w_dim))), w_dim)
  )
  zl_param_set(p, names[[2]], f32(0.25))
  g <- zl_graph(
    function(x) {
      pred <- zl_crossprod(
        zl_reshape(zl_param_tensor(p, names[[1]]), c(3, 1)),
        x$x
      ) +
        zl_param_tensor(p, names[[2]])
      list(loss = zl_mse(pred, x$y))
    },
    p,
    inputs = list(x = c(3, 8), y = c(1, 8)),
    loss = "loss"
  )
  list(p = p, tr = zl_trainer(g, opt, accumulate = accumulate))
}

two_param_data <- function(k) {
  withr::local_seed(600 + k)
  linear_data()
}
