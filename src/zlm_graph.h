/* zlm_graph.h: graphs and the forward pass (design §4, §6.2). */
#ifndef ZLM_GRAPH_H
#define ZLM_GRAPH_H

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "zlm_r.h"
#include "zlm_store.h"

enum { ZLM_GRAPH_BUILDING = 0, ZLM_GRAPH_READY = 1, ZLM_GRAPH_FAILED = 2 };

typedef struct {
  struct ggml_tensor *idx; /* an i32 input used as an index */
  int64_t bound;           /* every value must lie in [0, bound) */
  int unique;              /* and, for state writes, appear once */
} zlm_index_check;

typedef struct zlm_graph {
  zlm_store *store;             /* borrowed; the R object keeps it alive */
  struct ggml_context *ctx_in;  /* inputs, with a buffer of their own */
  ggml_backend_buffer_t buf_in;
  struct ggml_context *ctx;     /* nodes built by build(); never allocated,
                                   so ggml-opt can train on them (§4). The
                                   context being filled: when it runs out of
                                   room another, twice as large, takes over,
                                   and the full ones are kept in ctx_full */
  struct ggml_context **ctx_full;
  int n_ctx_full, cap_ctx_full;
  struct ggml_context *last_seen_ctx; /* the context of last_seen */
  struct ggml_context *ctx_graph; /* gf itself, sized when finished */
  struct ggml_cgraph *gf;
  struct ggml_context *ctx_fwd; /* the copy zl_forward() evaluates */
  struct ggml_cgraph *gf_fwd;
  struct ggml_tensor **out_fwd;
  ggml_gallocr_t galloc;
  ggml_backend_t backend;
  struct ggml_tensor **in;
  int *in_rank;
  int n_in;
  struct ggml_tensor **out;
  int n_out;
  char **out_names; /* the outputs' names, for the C table */
  int n_out_names;
  zlm_index_check *checks;
  int n_checks, cap_checks;
  /* the R call that made each node, for errors (design §6.2): node
     node_t[k] came from call node_c[k] of the list in the graph's
     protected value */
  struct ggml_tensor **node_t;
  int *node_c;
  int n_node, cap_node, n_calls;
  struct ggml_tensor *last_seen;
  /* the step zurand draws in this graph use (design §7.2): the trainer's
     count of steps, 0 before training */
  int64_t step;
  /* memory the graph's custom operations point to, freed with it */
  void **aux;
  int n_aux, cap_aux;
  /* state writes, computed on every run whether used or not */
  struct ggml_tensor **writes;
  int n_writes, cap_writes;
  /* constant tensors, each with a context and a buffer of its own */
  struct ggml_context **cctx;
  ggml_backend_buffer_t *cbuf;
  int n_const, cap_const;
  int state;
  int threads;
  double max_bytes, bytes_inputs, bytes_compute;
  double bytes_live; /* counted in zlm_live_add() until freed */
} zlm_graph;

zlm_graph *zlm_graph_from(SEXP x);
/* The graph of a pointer, or NULL; raises nothing (for the C table). */
zlm_graph *zlm_graph_peek(SEXP x);

/* The C table's offset write into an f32 input (design §8, registered in
   Stage 12): no R calls; 0 on success, nonzero for an unknown input, a
   graph not ready, an i32 input or a range outside the input. */
int zlm_api_input_write_f32_at(zlm_graph *g, const char *name, int64_t offset, const float *src, int64_t n);
SEXP zlm_input_write_at(SEXP gptr, SEXP name, SEXP offset, SEXP values);

#ifdef __cplusplus
extern "C" {
#endif
struct ggml_cgraph *zlm_graph_dup(struct ggml_context *ctx, struct ggml_cgraph *src, int n,
                                  struct ggml_tensor **map_in, struct ggml_tensor **map_out,
                                  int size, int grads);
#ifdef __cplusplus
}
#endif

SEXP zlm_graph_new(SEXP sptr, SEXP names, SEXP dims, SEXP types, SEXP max_bytes, SEXP threads);
SEXP zlm_live_bytes(void);
SEXP zlm_graph_free_(SEXP x);
SEXP zlm_graph_inputs(SEXP gptr);
SEXP zlm_graph_param(SEXP gptr, SEXP name);
SEXP zlm_tensor_info(SEXP h, SEXP gptr);
SEXP zlm_op(SEXP gptr, SEXP op, SEXP ha, SEXP hb, SEXP num, SEXP ints, SEXP call);
SEXP zlm_flash_attn(SEXP gptr, SEXP hq, SEXP hk, SEXP hv, SEXP hm, SEXP scale, SEXP call);
SEXP zlm_graph_finish(SEXP gptr, SEXP outputs);
SEXP zlm_graph_abandon(SEXP gptr);
SEXP zlm_graph_set_input(SEXP gptr, SEXP index, SEXP values);
SEXP zlm_graph_compute(SEXP gptr, SEXP which);
SEXP zlm_graph_info(SEXP gptr);
SEXP zlm_graph_call_of(SEXP gptr, struct ggml_tensor *t);
void zlm_graph_check_indices(zlm_graph *g);
/* One run of a ready graph whose indices were checked; no R calls. */
enum { ZLM_RUN_OK = 0, ZLM_RUN_MEMORY = 1, ZLM_RUN_INTERRUPT = 2, ZLM_RUN_FAILED = 3 };
int zlm_graph_run(zlm_graph *g, char *msg, size_t cap);
int zlm_graph_index_status(const zlm_graph *g, char *msg, size_t cap);
SEXP zlm_graph_output(SEXP gptr, SEXP index);
SEXP zlm_noise(SEXP gptr, SEXP key, SEXP dist, SEXP offset, SEXP dims, SEXP call);
SEXP zlm_rowloss_op(SEXP gptr, SEXP ha, SEXP hb, SEXP mode, SEXP scale, SEXP call);
SEXP zlm_rowloss_get(SEXP rlptr);
SEXP zlm_const(SEXP gptr, SEXP values, SEXP dims);
SEXP zlm_graph_store_ptr(SEXP gptr);
int zlm_graph_is_param(const zlm_graph *g, const struct ggml_tensor *t);

#endif
