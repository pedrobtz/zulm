# Writes, with zulm, the files tools/interop/st-check.py reads (design §11):
# safetensors at f32, f16 and bf16, whose tensors hold element i (in R's
# order) = i / 8 - 3, exact in every type; and a trainer-state GGUF after
# three AdamW steps, with the moments zulm reports beside it as doubles.
#
#   Rscript tools/interop/st-write.R <dir>
library(zulm)
dir <- commandArgs(TRUE)[[1L]]
shapes <- list(v = 7, m = c(3, 4), t = c(2, 3, 4))
for (type in c("f32", "f16", "bf16")) {
  p <- zl_params()
  for (n in names(shapes)) {
    d <- shapes[[n]]
    zl_param(p, n, d, init = zl_init_zeros())
    x <- seq(0, prod(d) - 1) / 8 - 3
    zl_param_set(p, n, if (length(d) > 1L) array(x, d) else x)
  }
  zl_save_safetensors(
    p,
    file.path(dir, sprintf("zulm-%s.safetensors", type)),
    type = type,
    metadata = list(source = "zulm")
  )
}
cat("wrote", length(shapes), "tensors in three safetensors files to", dir, "\n")

# A trainer's state: w (3 x 2) and b (2), three AdamW steps.
p <- zl_params()
zl_param(p, "w", c(3, 2), init = zl_init_zeros())
zl_param(p, "b", 2, init = zl_init_zeros())
zl_param_set(p, "w", matrix(seq(0, 5) / 8 - 3, 3, 2))
g <- zl_graph(
  function(x) {
    pred <- zl_crossprod(zl_param_tensor(p, "w"), x$x) + zl_param_tensor(p, "b")
    list(loss = zl_mse(pred, x$y))
  },
  p,
  list(x = c(3, 4), y = c(2, 4)),
  loss = "loss"
)
tr <- zl_trainer(g, zl_adamw(lr = 0.01))
data <- list(
  x = matrix(seq(-1, 1, length.out = 12), 3, 4),
  y = matrix(seq(1, -1, length.out = 8), 2, 4)
)
for (k in 1:3) {
  zl_step(tr, data)
}
zl_trainer_save(tr, file.path(dir, "zulm-trainer.gguf"))
state <- getFromNamespace("zlm_call", "zulm")
want <- c(
  as.vector(zl_param_get(p, "w")),
  as.vector(zl_param_get(p, "b")),
  unlist(state("zlm_trainer_opt_state", tr$ptr, "w")[1:2]),
  unlist(state("zlm_trainer_opt_state", tr$ptr, "b")[1:2])
)
writeBin(want, file.path(dir, "zulm-trainer.f64"), endian = "little")
cat("wrote a trainer-state file after three steps to", dir, "\n")
