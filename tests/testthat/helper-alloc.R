# Allocation failures inside the session (design §13.2, #55). zulm counts
# the allocations it and ggml make once armed, and fails the n-th, once, as
# the alloc-failure workflow's interposer does in a process of its own.

# The allocations fun() makes, none failed.
count_allocs <- function(fun) {
  zlm_call("zlm_alloc_fail_", -1)
  on.exit(zlm_call("zlm_alloc_fail_", 0))
  fun()
  zlm_call("zlm_alloc_fail_", -1)
}

# Runs fun() once per allocation it makes, with that one failed. Each run
# must complete, and then check() its result, or raise zulm_memory_error;
# any other condition fails the test, and a crash ends it. Returns the
# number of runs that raised, which is at least one when fun() reaches
# zulm's code.
sweep_allocs <- function(fun, check = function(x) NULL) {
  n <- count_allocs(fun)
  raised <- 0L
  for (i in seq_len(n)) {
    zlm_call("zlm_alloc_fail_", i)
    out <- tryCatch(fun(), zulm_memory_error = function(e) e)
    zlm_call("zlm_alloc_fail_", 0)
    if (inherits(out, "zulm_memory_error")) {
      raised <- raised + 1L
    } else {
      check(out)
    }
  }
  raised
}

# ggml frees nothing it built before an allocation failed, so the
# sweeps leak by design; valgrind's leak check would report every one.
skip_if_leak_checked <- function() {
  testthat::skip_if(
    nzchar(Sys.getenv("VALGRIND_OPTS")),
    "allocation-failure sweeps leak by design (the valgrind job)"
  )
}
