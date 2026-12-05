test_that("the package declares its family imports", {
  imports <- getNamespaceImports("zulm")
  expect_true(all(c("zujson", "zurand") %in% names(imports)))
})

test_that("the build record is read once, when the variant loads (#55)", {
  # zl_trainer_save() and zl_trainer_load() ask for the patches on every
  # call; a record written after loading must not be what they see
  ns <- asNamespace("zulm")
  zlm <- get(".zlm", envir = ns)
  dir <- withr::local_tempdir()
  writeLines(
    c("ZULM_CFLAGS: -march=elsewhere", "ZULM_CXXFLAGS: -march=elsewhere"),
    file.path(dir, "zulm-build.dcf")
  )
  before <- zulm_info()
  old <- zlm$path
  withr::defer(assign("path", old, envir = zlm))
  assign("path", file.path(dir, basename(old)), envir = zlm)
  expect_identical(zulm_info()$native_cflags, before$native_cflags)
  expect_identical(zulm_info()$ggml_patches, before$ggml_patches)
  expect_true(ns$zlm_has_patch("p12-opt-state-accessors.patch"))
})
