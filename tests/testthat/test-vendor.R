# Design §9.2: no diagnostic pragma may come back with a re-vendoring. The
# source tree is only reachable from a development checkout; CI also runs
# tools/verify-ggml on every pull request.

test_that("the vendored tree carries no diagnostic pragma", {
  tree <- ggml_tree()
  skip_if(!nzchar(tree), "source tree not available")
  files <- list.files(
    tree,
    pattern = "\\.(c|cpp|h)$",
    recursive = TRUE,
    full.names = TRUE
  )
  expect_gt(length(files), 40L)
  hits <- unlist(lapply(files, function(f) {
    grep(
      "#[[:space:]]*pragma[[:space:]]+(GCC|clang)[[:space:]]+diagnostic",
      readLines(f, warn = FALSE),
      value = TRUE
    )
  }))
  expect_length(hits, 0L)
})

test_that("ggml never qualifies the stdio names zlm_compat.h redirects", {
  tree <- ggml_tree()
  skip_if(!nzchar(tree), "source tree not available")
  files <- list.files(
    tree,
    pattern = "\\.(c|cpp|h)$",
    recursive = TRUE,
    full.names = TRUE
  )
  pattern <- "std::(printf|vprintf|fprintf|vfprintf|sprintf|fputs|puts|fputc|putc|putchar|fflush|fwrite|abort|_Exit)\\b"
  hits <- unlist(lapply(files, function(f) {
    grep(pattern, readLines(f, warn = FALSE), value = TRUE, perl = TRUE)
  }))
  expect_length(hits, 0L)
})

test_that("the build carries exactly patches P2, P7, P8, P10 and P12 on v1.2.0", {
  # P1, P9 and P11 are upstream from ggml 1.0.0 and 1.2.0 (design §9.3)
  info <- zulm_info()
  expect_identical(info$ggml_version, "1.2.0")
  expect_identical(
    info$ggml_patches,
    c(
      "p02-sub-div-broadcast-backward.patch",
      "p07-opt-global-norm-clipping.patch",
      "p08-c23-static-assert.patch",
      "p10-function-pointer-types.patch",
      "p12-opt-state-accessors.patch",
      "p13-out-prod-rows.patch"
    )
  )
  tree <- ggml_tree()
  skip_if(!nzchar(tree), "source tree not available")
  version <- readLines(file.path(tree, "VERSION"), warn = FALSE)
  expect_identical(grep("^tag: ", version, value = TRUE), "tag: v1.2.0")
  expect_identical(
    sub("^patch: ", "", grep("^patch: ", version, value = TRUE)),
    info$ggml_patches
  )
  expect_identical(
    sub("^commit: ", "", grep("^commit: ", version, value = TRUE)),
    info$ggml_commit
  )
})
