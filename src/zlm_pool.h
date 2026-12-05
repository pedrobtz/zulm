/* zlm_pool.h: the session's thread pool and interrupts (design §6.7). */
#ifndef ZLM_POOL_H
#define ZLM_POOL_H

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "zlm_glue.h"
#include "zlm_r.h"

/* Before every computation: the session's thread count and pool, and the
   interrupt check. Returns a ZLM_STATUS_* code (zlm_glue.h): a pool that
   could not be made is ZLM_STATUS_MEMORY or ZLM_STATUS_ENGINE. */
int zlm_prepare_backend(ggml_backend_t backend);
/* zlm_prepare_backend() and one computation, with failed allocations
   caught (zlm_guarded_alloc()); returns a ZLM_STATUS_* code and ggml's
   status in *st. After ZLM_STATUS_MEMORY the backend may hold a freed
   work buffer: it is abandoned, never used or freed again. */
int zlm_backend_compute(ggml_backend_t backend, struct ggml_cgraph *gf, enum ggml_status *st);
void zlm_backend_abandon(ggml_backend_t backend);

/* ggml calls that allocate, run under zlm_guarded(): NULL or 0 when
   memory ran out (design §13.2). No R calls. */
struct ggml_context *zlm_ggml_init(size_t mem_size, int no_alloc);
ggml_backend_buffer_t zlm_alloc_tensors(struct ggml_context *ctx);
ggml_backend_t zlm_backend_new(void);
ggml_gallocr_t zlm_gallocr_new(void);
int zlm_gallocr_reserve(ggml_gallocr_t galloc, struct ggml_cgraph *gf);
int zlm_gallocr_alloc(ggml_gallocr_t galloc, struct ggml_cgraph *gf);
ggml_backend_sched_t zlm_sched_new(ggml_backend_t *backend, size_t graph_size);
/* ggml_fopen(): NULL with errno ENOMEM when memory ran out. */
FILE *zlm_fopen(const char *path, const char *mode);
/* After it: whether the user interrupted it. */
int zlm_interrupted(void);
int zlm_threads_now(void);
/* Every CPU backend that computes is registered from creation to free:
   0 when memory ran out, and the backend must not compute. */
int zlm_backend_register(ggml_backend_t backend);
void zlm_backend_unregister(ggml_backend_t backend);

SEXP zlm_threads_(SEXP n);
SEXP zlm_poll_(SEXP poll);
SEXP zlm_cores(void);

#endif
