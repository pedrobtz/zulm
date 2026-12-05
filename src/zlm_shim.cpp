// zlm_shim.cpp: assertions during graph construction as R errors
// (design §13.2, layer 2), and allocation failures as memory errors.
//
// ggml_abort() calls the callback set by ggml_set_abort_callback() and then
// aborts. While zlm_guarded() runs, the callback throws instead of returning,
// so abort is never reached: the exception unwinds through ggml's C frames
// (they carry unwind tables by default on every supported platform) back to
// the catch below. Outside zlm_guarded() it records the message for the
// crash log and returns, and ggml stops the process: the fatal path.
//
// A failed allocation, in ggml or in the glue, reaches zlm_alloc_failed()
// (zlm_compat.h routes ggml's malloc, calloc and realloc through zlm_log.c,
// and ggml's own "insufficient memory" log records arrive there too). Under
// either guard it throws, before ggml can dereference the NULL or assert on
// it, and the guard reports ZLM_STATUS_MEMORY. zlm_guarded_alloc() arms
// only this: it runs computations, where an assertion in a kernel stays
// fatal (worker threads are running) but no allocation happens once the
// workers have started.
#include <cstring>
#include <new>

#include "zlm_glue.h"

namespace {

thread_local int guard_depth = 0;
thread_local int alloc_depth = 0;

struct engine_abort {
  char message[2048];
};

struct memory_failure {};

void copy_message(char *dst, size_t cap, const char *src) {
  if (cap == 0) {
    return;
  }
  std::strncpy(dst, src, cap - 1);
  dst[cap - 1] = '\0';
}

int run(void (*fn)(void *), void *data, char *msg, size_t msgsize) {
  int status = ZLM_STATUS_OK;
  try {
    fn(data);
  } catch (const engine_abort &e) {
    copy_message(msg, msgsize, e.message);
    status = ZLM_STATUS_ENGINE;
  } catch (const memory_failure &) {
    copy_message(msg, msgsize, "out of memory");
    status = ZLM_STATUS_MEMORY;
  } catch (const std::bad_alloc &) {
    copy_message(msg, msgsize, "out of memory");
    status = ZLM_STATUS_MEMORY;
  } catch (...) {
    copy_message(msg, msgsize, "unexpected C++ exception");
    status = ZLM_STATUS_INTERNAL;
  }
  return status;
}

}  // namespace

extern "C" void zlm_abort_callback(const char *message) {
  if (guard_depth > 0) {
    engine_abort e;
    copy_message(e.message, sizeof e.message, message);
    throw e;
  }
  zlm_fatal_message(message);
}

extern "C" void zlm_alloc_failed(void) {
  if (alloc_depth > 0) {
    throw memory_failure();
  }
}

extern "C" int zlm_guarded(void (*fn)(void *), void *data, char *msg, size_t msgsize) {
  guard_depth++;
  alloc_depth++;
  int status = run(fn, data, msg, msgsize);
  alloc_depth--;
  guard_depth--;
  return status;
}

extern "C" int zlm_guarded_alloc(void (*fn)(void *), void *data, char *msg, size_t msgsize) {
  alloc_depth++;
  int status = run(fn, data, msg, msgsize);
  alloc_depth--;
  return status;
}
