# The workload of the alloc-failure workflow (.github/workflows/alloc-failure.yaml).
#
#   Rscript tools/alloc-exercise.R <phase> setup   # the floor: stops before the phase
#   Rscript tools/alloc-exercise.R <phase> run     # the phase itself
#
# r-actions' alloc-failure.yml fails one allocation per run, counted from the
# floor, so each phase does its setup in both commands and its work only in
# the second: the sweep then starts at the phase's first allocation. Phases:
#
#   store  a store, parameters, set and get
#   graph  graph construction and a forward pass
#   train  a trainer, two steps and a gradient
#   files  GGUF and safetensors written and read back, and a trainer's state
#
# An injected failure must end the run with an R error, never a signal. The
# error's classes are printed, so the workflow can tell zulm's
# zulm_memory_error from R's own. A run that completes checks its results,
# so a failure that is swallowed and leaves a wrong value is an error too.
args <- commandArgs(trailingOnly = TRUE)
phase <- args[[1]]
work <- identical(args[[2]], "run")
stopifnot(phase %in% c("store", "graph", "train", "files"))

suppressPackageStartupMessages(library(zulm))
dir <- file.path(tempdir(), "zulm-alloc")
dir.create(dir, showWarnings = FALSE)
x <- array(as.double(1:24) / 24, c(3, 8))
y <- matrix(as.double(c(1, -2, 0.5) %*% x), 1, 8)

make_store <- function() {
  p <- zl_params()
  zl_param(p, "w", c(3, 1), init = zl_init_zeros())
  zl_param(p, "b", 1, init = zl_init_ones())
  zl_param_set(p, "w", matrix(c(0.5, 0, -0.5), 3, 1))
  p
}

make_graph <- function(p) {
  zl_graph(
    function(i) {
      pred <- zl_crossprod(zl_param_tensor(p, "w"), i$x) +
        zl_param_tensor(p, "b")
      list(pred = pred, loss = zl_mse(pred, i$y))
    },
    p,
    inputs = list(x = c(3, 8), y = c(1, 8)),
    loss = "loss"
  )
}

phases <- list(
  store = function() {
    p <- make_store()
    stopifnot(
      identical(zl_param_names(p), c("w", "b")),
      identical(as.vector(zl_param_get(p, "w")), c(0.5, 0, -0.5)),
      identical(zl_param_get(p, "b"), 1)
    )
  },
  graph = function(p) {
    g <- make_graph(p)
    out <- zl_forward(g, list(x = x, y = y))
    want <- crossprod(c(0.5, 0, -0.5), x) + 1
    stopifnot(isTRUE(all.equal(
      as.vector(out$pred),
      as.vector(want),
      tolerance = 1e-6
    )))
  },
  train = function(p, g) {
    tr <- zl_trainer(g, zl_adamw(lr = 0.01))
    l1 <- zl_step(tr, list(x = x, y = y))
    l2 <- zl_step(tr, list(x = x, y = y))
    gw <- zl_grad(tr, "w")
    stopifnot(
      is.finite(l1),
      is.finite(l2),
      l2 < l1,
      length(gw) == 3L,
      all(is.finite(gw))
    )
  },
  files = function(p, g) {
    gguf <- file.path(dir, "p.gguf")
    zl_save(p, gguf)
    q <- zl_load(gguf)
    stopifnot(identical(zl_param_get(q, "w"), zl_param_get(p, "w")))
    st <- file.path(dir, "p.safetensors")
    zl_save_safetensors(p, st)
    r <- zl_safetensors_read(st)
    stopifnot(identical(as.vector(r$w), as.vector(zl_param_get(p, "w"))))
    filled <- zl_load_safetensors(q, st)
    stopifnot(identical(sort(filled), c("b", "w")))
    tr <- zl_trainer(g, zl_adamw(lr = 0.01))
    zl_step(tr, list(x = x, y = y))
    state <- file.path(dir, "tr.gguf")
    zl_trainer_save(tr, state)
    zl_trainer_load(tr, state)
  }
)

# The setup each phase builds on, run in both commands.
p <- if (phase != "store") make_store()
g <- if (phase %in% c("train", "files")) make_graph(p)
setup <- list(
  store = list(),
  graph = list(p),
  train = list(p, g),
  files = list(p, g)
)

if (work) {
  tryCatch(
    do.call(phases[[phase]], setup[[phase]]),
    error = function(e) {
      cat("alloc-exercise error classes:", class(e), "\n")
      cat("alloc-exercise error message:", conditionMessage(e), "\n")
      quit(save = "no", status = 1)
    }
  )
  cat("alloc-exercise:", phase, "ok\n")
}
