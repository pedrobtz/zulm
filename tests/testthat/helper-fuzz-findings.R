# Helpers of test-fuzz-findings.R.

# A graph whose loss is the sum of build(w), trained one step, with w a
# 4 x 4 x 4 x 4 parameter of ones and one unused input.
train_once <- function(build, dim = c(4, 4, 4, 4), clip_norm = NULL) {
  p <- zl_params()
  zl_param(p, "w", dim, init = zl_init_ones())
  g <- zl_graph(
    function(x) list(loss = zl_sum(build(zl_param_tensor(p, "w"))) + 0 * zl_sum(x$x)),
    p,
    inputs = list(x = 1),
    loss = "loss"
  )
  tr <- zl_trainer(g, zl_sgd(lr = 0.1), clip_norm = clip_norm)
  zl_step(tr, list(x = 0))
}

# A copy of the GGUF file `path` with the little-endian int32 `value`
# written `after` bytes past the end of the one string `name` (u64 length
# and bytes) in it; or, with `value = NULL`, the file cut there.
gguf_poke <- function(path, name, after = 0L, value = NULL) {
  bytes <- readBin(path, "raw", file.size(path))
  key <- c(writeBin(nchar(name, "bytes"), raw(), size = 4, endian = "little"), raw(4), charToRaw(name))
  at <- which(vapply(seq_len(length(bytes) - length(key)), function(i) {
    identical(bytes[i:(i + length(key) - 1L)], key)
  }, logical(1)))
  stopifnot(length(at) == 1L)
  pos <- at + length(key) + after
  bytes <- if (is.null(value)) {
    bytes[seq_len(pos - 1L)]
  } else {
    replace(bytes, pos:(pos + 3L), writeBin(as.integer(value), raw(), size = 4, endian = "little"))
  }
  out <- tempfile(fileext = ".gguf")
  writeBin(bytes, out)
  out
}
