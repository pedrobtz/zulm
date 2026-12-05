/* zlm_glue.h: internal declarations shared by zulm's C and C++ glue. */
#ifndef ZLM_GLUE_H
#define ZLM_GLUE_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* zlm_log.c */
void zlm_log_append(const char *s, size_t n);
void zlm_log_record(int level, const char *s, size_t n);
int zlm_log_pending(void);
size_t zlm_log_take(char *out, size_t cap, int *dropped);
void zlm_fatal_message(const char *msg);

/* zlm_shim.cpp: design §13.2. zlm_guarded() runs fn(data) with the abort
   callback armed: a ggml assertion inside fn unwinds back here and is
   reported as ZLM_STATUS_ENGINE with ggml's message in msg. fn must not
   touch R (no PROTECT, no allocation, no error). */
enum {
  ZLM_STATUS_OK = 0,
  ZLM_STATUS_ENGINE = 1,
  ZLM_STATUS_MEMORY = 2,
  ZLM_STATUS_INTERNAL = 3
};
int zlm_guarded(void (*fn)(void *), void *data, char *msg, size_t msgsize);
void zlm_abort_callback(const char *message);

/* A failed allocation (design §13.2): under zlm_guarded() or
   zlm_guarded_alloc() it unwinds to the guard, which returns
   ZLM_STATUS_MEMORY; elsewhere it returns and the caller sees NULL.
   zlm_guarded_alloc() arms only this, for computations: an assertion
   there stays fatal. */
void zlm_alloc_failed(void);
int zlm_guarded_alloc(void (*fn)(void *), void *data, char *msg, size_t msgsize);

/* zlm_log.c: the allocators of ggml (zlm_compat.h) and of the glue
   (zlm_alloc.h). Each calls zlm_alloc_failed() when it returns NULL for a
   request of more than 0 bytes. zlm_alloc_fail_at(n) makes the n-th
   allocation from now fail, once, for the tests; 0 disarms it. */
void *zlm_malloc(size_t n);
void *zlm_calloc(size_t n, size_t size);
void *zlm_realloc(void *p, size_t n);
void zlm_alloc_fail_at(long n);
long zlm_alloc_count(void);

/* zlm_glue.c: the C memory held by live graphs and trainers, which R's
   garbage collector cannot see (design §6.6); main thread only. */
void zlm_live_add(double bytes);
double zlm_live_get(void);

/* The variant this shared object was built as (set by its R_init_). */
extern const char *zlm_variant_name;

#ifdef __cplusplus
}
#endif

#endif
