test_that("GGUF round-trips values, shapes and order at f32", {
  p <- zl_params()
  zl_param(p, "m", c(3, 1), init = zl_init_normal(1))
  zl_param(p, "t", c(2, 3, 4), init = zl_init_uniform(2))
  zl_param(p, "q", c(1, 2, 1, 2), init = zl_init_normal(1))
  zl_param(p, "v", 7, init = zl_init_normal(1))
  path <- withr::local_tempfile(fileext = ".gguf")
  expect_identical(zl_save(p, path), path)
  q <- zl_load(path)
  expect_identical(zl_param_names(q), zl_param_names(p))
  for (n in zl_param_names(p)) {
    expect_identical(zl_param_get(q, n), zl_param_get(p, n))
  }
  expect_identical(dim(zl_param_get(q, "m")), c(3L, 1L))
  expect_identical(dim(zl_param_get(q, "q")), c(1L, 2L, 1L, 2L))
})

test_that("saving as f16 or bf16 rounds, and loading widens to f32", {
  withr::local_seed(3)
  p <- zl_params()
  zl_param(p, "w", c(8, 5))
  zl_param_set(p, "w", matrix(runif(40, -3, 3), 8, 5))
  for (type in c("f16", "bf16")) {
    path <- withr::local_tempfile(fileext = ".gguf")
    zl_save(p, path, type = type)
    q <- zl_load(path)
    h <- zl_params()
    zl_param(h, "w", c(8, 5), type = type)
    zl_param_set(h, "w", zl_param_get(p, "w"))
    expect_identical(zl_param_get(q, "w"), zl_param_get(h, "w"))
    expect_identical(zl_param_tensor(q, "w")$type, "f32")
  }
})

test_that("half-precision stores save at f32 exactly", {
  p <- zl_params()
  zl_param(p, "h", c(4, 4), type = "f16")
  path <- withr::local_tempfile(fileext = ".gguf")
  zl_save(p, path)
  expect_identical(zl_param_get(zl_load(path), "h"), zl_param_get(p, "h"))
})

test_that("metadata round-trips", {
  p <- make_store()
  meta <- list(
    name = "tiny",
    tags = c("a", "b"),
    width = 64L,
    sizes = c(1L, 2L, 3L),
    lr = 0.001,
    grid = c(0.5, 1.5),
    trained = TRUE,
    flags = c(TRUE, FALSE)
  )
  path <- withr::local_tempfile(fileext = ".gguf")
  zl_save(p, path, metadata = meta)
  expect_identical(attr(zl_load(path), "metadata"), meta)
  zl_save(p, path)
  expect_identical(
    attr(zl_load(path), "metadata"),
    structure(list(), names = character())
  )
})

test_that("an empty store round-trips", {
  path <- withr::local_tempfile(fileext = ".gguf")
  zl_save(zl_params(), path)
  expect_identical(zl_param_names(zl_load(path)), character())
})

test_that("bad metadata is refused", {
  p <- make_store()
  path <- withr::local_tempfile(fileext = ".gguf")
  expect_error(
    zl_save(p, path, metadata = list(1)),
    class = "zulm_invalid_argument"
  )
  expect_error(
    zl_save(p, path, metadata = list(a = NA)),
    class = "zulm_invalid_argument"
  )
  expect_error(
    zl_save(p, path, metadata = list(a = list(1))),
    class = "zulm_invalid_argument"
  )
  expect_error(
    zl_save(p, path, metadata = list(a = character())),
    class = "zulm_invalid_argument"
  )
  expect_error(
    zl_save(p, path, metadata = list(zulm.x = 1)),
    class = "zulm_invalid_argument"
  )
  expect_error(
    zl_save(p, path, metadata = "x"),
    class = "zulm_invalid_argument"
  )
  expect_error(zl_save(p, path, type = "q4"), class = "zulm_type_error")
  expect_false(file.exists(path))
})

test_that("unreadable files are zulm_file_error", {
  dir <- withr::local_tempdir()
  expect_error(
    zl_load(file.path(dir, "missing.gguf")),
    class = "zulm_file_error"
  )
  expect_error(zl_load(dir), class = "zulm_file_error")
  junk <- file.path(dir, "junk.gguf")
  writeBin(as.raw(0:255), junk)
  expect_error(zl_load(junk), class = "zulm_file_error")
  good <- file.path(dir, "good.gguf")
  p <- zl_params()
  zl_param(p, "w", c(50, 20))
  zl_save(p, good)
  bytes <- readBin(good, "raw", file.size(good))
  # the last 100 bytes always include tensor data: padding is under 32
  for (n in c(4L, 30L, 100L, length(bytes) - 100L)) {
    cut <- file.path(dir, sprintf("cut%d.gguf", n))
    writeBin(bytes[seq_len(n)], cut)
    expect_error(zl_load(cut), class = "zulm_file_error")
  }
  expect_error(
    zl_save(make_store(), file.path(dir, "no", "such", "dir.gguf")),
    class = "zulm_file_error"
  )
})

test_that("a file whose tensors exceed the memory cap is refused", {
  p <- zl_params()
  zl_param(p, "w", c(100, 100))
  path <- withr::local_tempfile(fileext = ".gguf")
  zl_save(p, path)
  withr::local_options(zulm.max_bytes = 1000)
  expect_error(zl_load(path), class = "zulm_memory_error")
})

test_that("a trainer-state file round-trips to the same bytes", {
  dir <- withr::local_tempdir()
  for (opt in list(zl_adamw(lr = 0.1, weight_decay = 0.01), zl_sgd(lr = 0.1))) {
    a <- two_param_trainer(opt, accumulate = 2L)
    for (k in 1:6) {
      zl_step(a$tr, two_param_data(k))
    }
    first <- file.path(dir, "first.gguf")
    again <- file.path(dir, "again.gguf")
    zl_trainer_save(a$tr, first)
    b <- two_param_trainer(opt, accumulate = 2L)
    zl_trainer_load(b$tr, first)
    zl_trainer_save(b$tr, again)
    expect_identical(
      readBin(again, "raw", file.size(again)),
      readBin(first, "raw", file.size(first))
    )
  }
})

test_that("zl_load() reads a trainer-state file's parameters without its moments", {
  path <- withr::local_tempfile(fileext = ".gguf")
  a <- two_param_trainer(zl_adamw(lr = 0.1), accumulate = 2L)
  for (k in 1:4) {
    zl_step(a$tr, two_param_data(k))
  }
  zl_trainer_save(a$tr, path)
  p <- zl_load(path)
  expect_identical(zl_param_names(p), c("w", "b"))
  expect_identical(zl_param_get(p, "w"), zl_param_get(a$p, "w"))
  expect_identical(zl_param_get(p, "b"), zl_param_get(a$p, "b"))
  meta <- attr(p, "metadata")
  expect_identical(meta[["zulm.opt.type"]], "adamw")
  expect_identical(meta[["zulm.opt.accumulate"]], 2L)
  expect_identical(meta[["zulm.opt.steps"]], 4)
  expect_identical(meta[["zulm.opt.iter"]], 3)
  # a plain store's tensors named like moments are still read
  q <- zl_params()
  zl_param(q, "zulm.opt.m.w", 2, init = zl_init_ones())
  zl_save(q, path)
  expect_identical(zl_param_names(zl_load(path)), "zulm.opt.m.w")
})

test_that("a failed allocation saving or loading GGUF is zulm_memory_error (#55)", {
  skip_if_leak_checked()
  p <- make_store()
  path <- withr::local_tempfile(fileext = ".gguf")
  zl_save(p, path, type = "f16", metadata = list(by = "zulm", n = 1:3))
  want <- readBin(path, "raw", file.size(path))
  raised <- sweep_allocs(
    function() {
      out <- withr::local_tempfile(fileext = ".gguf")
      zl_save(p, out, type = "f16", metadata = list(by = "zulm", n = 1:3))
      readBin(out, "raw", file.size(out))
    },
    function(bytes) expect_identical(bytes, want)
  )
  expect_gt(raised, 0L)
  raised <- sweep_allocs(
    function() zl_load(path),
    function(q) {
      expect_identical(zl_param_get(q, "w"), zl_param_get(p, "w"))
      expect_identical(attr(q, "metadata")$n, 1:3)
    }
  )
  expect_gt(raised, 0L)
})

test_that("GGUF INT32 metadata of -2^31 reads as a number, not NA (#70)", {
  p <- zl_params()
  zl_param(p, "w", 2, init = zl_init_ones())
  path <- withr::local_tempfile(fileext = ".gguf")
  zl_save(p, path, metadata = list(kk = 7L, aa = c(7L, 5L)))
  # the scalar follows its u32 type; the array's first element follows its
  # u32 type, u32 element type and u64 count
  path <- gguf_poke(path, "kk", after = 4L, value = NA_integer_)
  path <- gguf_poke(path, "aa", after = 16L, value = NA_integer_)
  meta <- attr(zl_load(path), "metadata")
  expect_identical(meta$kk, -2^31)
  expect_identical(meta$aa, c(-2^31, 5))
})

test_that("GGUF error messages carry no log record framing (#73)", {
  path <- withr::local_tempfile(fileext = ".gguf")
  writeBin(charToRaw("not a gguf file at all"), path)
  err <- expect_error(zl_load(path), class = "zulm_file_error")
  expect_false(grepl("\x1e", conditionMessage(err), fixed = TRUE))
})

test_that("GGUF tensor names are checked as zl_param() checks them (#77)", {
  # a GGUF v3 file of one f32 tensor of two values named by `name`
  one_tensor <- function(name, env = parent.frame()) {
    u32 <- function(x) {
      writeBin(as.integer(x), raw(), size = 4, endian = "little")
    }
    u64 <- function(x) c(u32(x), raw(4))
    head <- c(
      charToRaw("GGUF"),
      u32(3),
      u64(1),
      u64(0),
      u64(length(name)),
      name,
      u32(1),
      u64(2),
      u32(0),
      u64(0)
    )
    path <- withr::local_tempfile(fileext = ".gguf", .local_envir = env)
    writeBin(
      c(
        head,
        raw((32 - length(head) %% 32) %% 32),
        writeBin(c(1, 2), raw(), size = 4)
      ),
      path
    )
    path
  }
  ok <- one_tensor(charToRaw("w"))
  expect_identical(zl_param_get(zl_load(ok), "w"), c(1, 2))
  expect_error(zl_load(one_tensor(raw())), class = "zulm_file_error")
  expect_error(
    zl_load(one_tensor(as.raw(c(0x77, 0xff)))),
    class = "zulm_file_error"
  )
  expect_error(
    zl_load(one_tensor(as.raw(c(0xc0, 0x80)))),
    class = "zulm_file_error"
  )
})

test_that("the GGUF alignment key is refused before the writer sees it (#79)", {
  p <- zl_params()
  zl_param(p, "w", 2, init = zl_init_ones())
  path <- withr::local_tempfile(fileext = ".gguf")
  for (v in list(64L, 64, "64")) {
    expect_error(
      zl_save(p, path, metadata = list(general.alignment = v)),
      class = "zulm_invalid_argument"
    )
  }
  expect_false(file.exists(path))
})
