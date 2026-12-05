/* zlm_alloc.h: the glue's malloc(), calloc() and realloc() through
   zlm_log.c, as zlm_compat.h routes ggml's (design §13.2). A NULL result
   is still returned, and checked, outside a guard; inside zlm_guarded()
   it unwinds to the guard as ZLM_STATUS_MEMORY. The tests can fail any
   one of them (zlm_alloc_fail_at()). Include it after every system
   header. */
#ifndef ZLM_ALLOC_H
#define ZLM_ALLOC_H

#include <stdlib.h>

#include "zlm_glue.h"

#undef malloc
#undef calloc
#undef realloc
#define malloc(...) zlm_malloc(__VA_ARGS__)
#define calloc(...) zlm_calloc(__VA_ARGS__)
#define realloc(...) zlm_realloc(__VA_ARGS__)

#endif
