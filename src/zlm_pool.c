/*
 * zlm_pool.c: the session's thread pool and interrupts (design §6.7).
 *
 * One persistent ggml thread pool serves every computation; it is
 * recreated when zl_threads() changes its size, and abandoned without
 * being joined in a forked child, which creates its own on first use.
 * Idle workers sleep (poll 0) rather than spin. Every computation installs
 * the CPU backend's abort callback, which ggml calls between nodes on
 * worker 0, the calling thread: it checks for a user interrupt inside
 * R_ToplevelExec(), so no longjmp crosses ggml's frames, and stops the
 * computation; the caller then signals zulm_interrupt.
 */
#define R_NO_REMAP
#include <R.h>
#include <R_ext/Utils.h>
#include <Rinternals.h>

#if defined(_WIN32)
#include <process.h>
#include <windows.h>
#define zlm_getpid _getpid
#else
#include <unistd.h>
#define zlm_getpid getpid
#endif

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "zlm_glue.h"
#include "zlm_pool.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include "zlm_alloc.h"

static struct ggml_threadpool *zlm_tp = NULL;
static int zlm_tp_n = 0;
static long zlm_tp_pid = 0;
static int zlm_tp_poll = 0;
static int zlm_n_threads = 1;
static volatile int zlm_was_interrupted = 0;

/* Every live CPU backend: ggml_backend_cpu_set_threadpool() pauses a
   backend's previous pool, so a pool may be freed only after every backend
   that holds it has been detached from it. */
static ggml_backend_t *zlm_backends = NULL;
static int zlm_n_backends = 0, zlm_cap_backends = 0;

int zlm_backend_register(ggml_backend_t backend) {
  if (zlm_n_backends == zlm_cap_backends) {
    int cap = zlm_cap_backends ? 2 * zlm_cap_backends : 16;
    ggml_backend_t *b = (ggml_backend_t *) realloc(zlm_backends, (size_t) cap * sizeof *b);
    if (b == NULL) return 0;
    zlm_backends = b;
    zlm_cap_backends = cap;
  }
  zlm_backends[zlm_n_backends++] = backend;
  return 1;
}

void zlm_backend_unregister(ggml_backend_t backend) {
  for (int i = 0; i < zlm_n_backends; i++) {
    if (zlm_backends[i] == backend) {
      zlm_backends[i] = zlm_backends[--zlm_n_backends];
      return;
    }
  }
}

static void pool_free(void) {
  if (zlm_tp == NULL) return;
  for (int i = 0; i < zlm_n_backends; i++) {
    ggml_backend_cpu_set_threadpool(zlm_backends[i], NULL);
  }
  ggml_threadpool_free(zlm_tp);
  zlm_tp = NULL;
  zlm_tp_n = 0;
}

static void check_interrupt(void *data) {
  (void) data;
  R_CheckUserInterrupt();
}

/* ggml's abort callback: true stops the computation. */
static bool interrupt_cb(void *data) {
  (void) data;
  if (zlm_was_interrupted) return true;
  if (!R_ToplevelExec(check_interrupt, NULL)) {
    zlm_was_interrupted = 1;
    return true;
  }
  return false;
}

struct prepare_job {
  ggml_backend_t backend;
};

static void prepare_body(void *data) {
  ggml_backend_t backend = ((struct prepare_job *) data)->backend;
  int n = zlm_n_threads > 0 ? zlm_n_threads : 1;
  long pid = (long) zlm_getpid();
  if (zlm_tp != NULL && zlm_tp_pid != pid) {
    /* a forked child: the parent's workers do not exist here */
    zlm_tp = NULL;
    zlm_tp_n = 0;
  }
  if (n > 1) {
    if (zlm_tp == NULL || zlm_tp_n != n) {
      pool_free();
      struct ggml_threadpool_params params = ggml_threadpool_params_default(n);
      params.poll = (uint32_t) zlm_tp_poll;
      zlm_tp = ggml_threadpool_new(&params);
      zlm_tp_n = zlm_tp ? n : 0;
      zlm_tp_pid = pid;
    }
    ggml_backend_cpu_set_threadpool(backend, zlm_tp);
  } else {
    ggml_backend_cpu_set_threadpool(backend, NULL);
  }
  ggml_backend_cpu_set_n_threads(backend, n);
  zlm_was_interrupted = 0;
  ggml_backend_cpu_set_abort_callback(backend, interrupt_cb, NULL);
}

/* A new pool allocates, and starts threads: guarded, so running out of
   either is a status, not an assertion. */
int zlm_prepare_backend(ggml_backend_t backend) {
  struct prepare_job j = { backend };
  char msg[256];
  return zlm_guarded(prepare_body, &j, msg, sizeof msg);
}

struct compute_job {
  ggml_backend_t backend;
  struct ggml_cgraph *gf;
  enum ggml_status st;
};

static void compute_body(void *data) {
  struct compute_job *j = (struct compute_job *) data;
  j->st = ggml_backend_graph_compute(j->backend, j->gf);
}

int zlm_backend_compute(ggml_backend_t backend, struct ggml_cgraph *gf, enum ggml_status *st) {
  *st = GGML_STATUS_FAILED;
  int rc = zlm_prepare_backend(backend);
  if (rc != ZLM_STATUS_OK) return rc;
  struct compute_job j = { backend, gf, GGML_STATUS_FAILED };
  char msg[256];
  rc = zlm_guarded_alloc(compute_body, &j, msg, sizeof msg);
  *st = j.st;
  return rc;
}

void zlm_backend_abandon(ggml_backend_t backend) {
  if (backend == NULL) return;
  ggml_backend_cpu_set_threadpool(backend, NULL);
  zlm_backend_unregister(backend);
}

/* ---- ggml calls that allocate, under the guard -------------------------- */

struct ctor_job {
  int kind;
  size_t size;
  int flag;
  void *a, *b;
  void *out;
  int ok;
};

enum { CTOR_INIT, CTOR_TENSORS, CTOR_BACKEND, CTOR_GALLOCR, CTOR_RESERVE, CTOR_ALLOC, CTOR_SCHED, CTOR_FOPEN };

static void ctor_body(void *data) {
  struct ctor_job *j = (struct ctor_job *) data;
  switch (j->kind) {
    case CTOR_INIT: {
      struct ggml_init_params p = { j->size, NULL, j->flag != 0 };
      j->out = ggml_init(p);
    } break;
    case CTOR_TENSORS:
      j->out = ggml_backend_alloc_ctx_tensors_from_buft((struct ggml_context *) j->a, ggml_backend_cpu_buffer_type());
      break;
    case CTOR_BACKEND:
      j->out = ggml_backend_cpu_init();
      break;
    case CTOR_GALLOCR:
      j->out = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
      break;
    case CTOR_RESERVE:
      j->ok = ggml_gallocr_reserve((ggml_gallocr_t) j->a, (struct ggml_cgraph *) j->b);
      break;
    case CTOR_ALLOC:
      j->ok = ggml_gallocr_alloc_graph((ggml_gallocr_t) j->a, (struct ggml_cgraph *) j->b);
      break;
    case CTOR_SCHED:
      j->out = ggml_backend_sched_new((ggml_backend_t *) j->a, NULL, 1, j->size, false, false);
      break;
    case CTOR_FOPEN:
      j->out = ggml_fopen((const char *) j->a, (const char *) j->b);
      j->ok = errno;
      break;
  }
}

static struct ctor_job ctor_run(int kind, size_t size, int flag, void *a, void *b) {
  struct ctor_job j = { kind, size, flag, a, b, NULL, 0 };
  char msg[256];
  if (zlm_guarded(ctor_body, &j, msg, sizeof msg) != ZLM_STATUS_OK) {
    j.out = NULL;
    j.ok = 0;
  }
  return j;
}

struct ggml_context *zlm_ggml_init(size_t mem_size, int no_alloc) {
  return (struct ggml_context *) ctor_run(CTOR_INIT, mem_size, no_alloc, NULL, NULL).out;
}

ggml_backend_buffer_t zlm_alloc_tensors(struct ggml_context *ctx) {
  return (ggml_backend_buffer_t) ctor_run(CTOR_TENSORS, 0, 0, ctx, NULL).out;
}

ggml_backend_t zlm_backend_new(void) {
  return (ggml_backend_t) ctor_run(CTOR_BACKEND, 0, 0, NULL, NULL).out;
}

ggml_gallocr_t zlm_gallocr_new(void) {
  return (ggml_gallocr_t) ctor_run(CTOR_GALLOCR, 0, 0, NULL, NULL).out;
}

int zlm_gallocr_reserve(ggml_gallocr_t galloc, struct ggml_cgraph *gf) {
  return ctor_run(CTOR_RESERVE, 0, 0, galloc, gf).ok;
}

int zlm_gallocr_alloc(ggml_gallocr_t galloc, struct ggml_cgraph *gf) {
  return ctor_run(CTOR_ALLOC, 0, 0, galloc, gf).ok;
}

/* ggml_fopen() converts the path with GGML_MALLOC on Windows, which aborts
   when it gets NULL: under the guard that is ENOMEM instead. */
FILE *zlm_fopen(const char *path, const char *mode) {
  struct ctor_job j = { CTOR_FOPEN, 0, 0, (void *) path, (void *) mode, NULL, 0 };
  char msg[256];
  errno = 0;
  if (zlm_guarded(ctor_body, &j, msg, sizeof msg) != ZLM_STATUS_OK) {
    errno = ENOMEM;
    return NULL;
  }
  errno = j.ok;
  return (FILE *) j.out;
}

ggml_backend_sched_t zlm_sched_new(ggml_backend_t *backend, size_t graph_size) {
  return (ggml_backend_sched_t) ctor_run(CTOR_SCHED, graph_size, 0, backend, NULL).out;
}

int zlm_interrupted(void) {
  return zlm_was_interrupted;
}

int zlm_threads_now(void) {
  return zlm_n_threads;
}

SEXP zlm_threads_(SEXP n) {
  int old = zlm_n_threads;
  if (!Rf_isNull(n)) zlm_n_threads = Rf_asInteger(n);
  return Rf_ScalarInteger(old);
}

/* Internal: ggml's polling level for new pools (design §6.7 measures it). */
SEXP zlm_poll_(SEXP poll) {
  int old = zlm_tp_poll;
  if (!Rf_isNull(poll)) {
    zlm_tp_poll = Rf_asInteger(poll);
    pool_free();
  }
  return Rf_ScalarInteger(old);
}

SEXP zlm_cores(void) {
#if defined(_WIN32)
  SYSTEM_INFO si;
  GetSystemInfo(&si);
  return Rf_ScalarInteger((int) si.dwNumberOfProcessors);
#else
  long n = sysconf(_SC_NPROCESSORS_ONLN);
  return Rf_ScalarInteger(n > 0 ? (int) n : 1);
#endif
}
