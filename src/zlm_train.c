/*
 * zlm_train.c: gradients and training (design §6.2 to §6.4).
 *
 * The backward pre-check walks a graph's original nodes from the loss and
 * refuses, naming the operation and the R call, any node on a gradient
 * path whose operation has no backward pass in the vendored ggml: ggml
 * would abort in ggml_compute_backward().
 *
 * zl_grad() builds a backward graph of its own on a copy of the forward
 * graph (ggml_build_backward_expand), allocates it with ggml's graph
 * allocator and reads the parameters' gradients. zl_step() trains through
 * ggml-opt with static graphs on the original nodes, which zl_forward()
 * never allocates (zlm_dup.cpp).
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-opt.h"
#include "gguf.h"
#include "zlm_glue.h"
#include "zlm_graph.h"
#include "zlm_pool.h"
#include "zlm_r.h"
#include "zlm_store.h"
#include "zlm_train.h"
#include "zlm_alloc.h"

/* ---- the backward pre-check ------------------------------------------ */

static int unary_has_backward(enum ggml_unary_op u) {
  switch (u) {
    case GGML_UNARY_OP_ABS:
    case GGML_UNARY_OP_SGN:
    case GGML_UNARY_OP_NEG:
    case GGML_UNARY_OP_STEP:
    case GGML_UNARY_OP_RELU:
    case GGML_UNARY_OP_SILU:
    case GGML_UNARY_OP_EXP:
    case GGML_UNARY_OP_EXPM1:
    case GGML_UNARY_OP_SOFTPLUS:
    case GGML_UNARY_OP_TANH:
      return 1;
    default:
      return 0;
  }
}

/* Whether ggml computes `t`'s backward pass, given which sources need a
   gradient. Read from ggml_compute_backward() at v1.2.0 with patches P2 and
   P7 (design §9.3). */
static int has_backward(const struct ggml_tensor *t, const int *src_needs) {
  switch (t->op) {
    case GGML_OP_DUP:
    case GGML_OP_ADD:
    case GGML_OP_ACC:
    case GGML_OP_SUB:
    case GGML_OP_MUL:
    case GGML_OP_DIV:
    case GGML_OP_SQR:
    case GGML_OP_SQRT:
    case GGML_OP_LOG:
    case GGML_OP_SIN:
    case GGML_OP_COS:
    case GGML_OP_SUM:
    case GGML_OP_SUM_ROWS:
    case GGML_OP_MEAN:
    case GGML_OP_REPEAT:
    case GGML_OP_REPEAT_BACK:
    case GGML_OP_RMS_NORM:
    case GGML_OP_SCALE:
    case GGML_OP_SET:
    case GGML_OP_CONT:
    case GGML_OP_RESHAPE:
    case GGML_OP_PERMUTE:
    case GGML_OP_TRANSPOSE:
    case GGML_OP_TRI:
    case GGML_OP_ROPE:
    case GGML_OP_CONCAT:
      return 1;
    case GGML_OP_VIEW: {
      /* the backward is ggml_acc(), which keeps the offset and strides in
         int32 parameters and, from ggml 1.2.0, asserts an offset under
         2^30 bytes */
      size_t offset;
      memcpy(&offset, t->op_params, sizeof offset);
      return offset < ((size_t) 1 << 30) && t->nb[1] <= INT32_MAX && t->nb[2] <= INT32_MAX &&
             t->nb[3] <= INT32_MAX;
    }
    case GGML_OP_CROSS_ENTROPY_LOSS:
      /* ggml has no gradient for the labels */
      return !src_needs[1];
    case GGML_OP_CPY:
      /* a copy between types is zl_cast(), forward only */
      return t->type == t->src[0]->type;
    case GGML_OP_MUL_MAT:
      /* b's gradient is out_prod(a, ...), which the CPU backend runs for
         an f32 a only: an f16 or bf16 a (a cast, a half weight) leaves the
         node to no backend, and ggml's scheduler asserts */
      if (src_needs[1] && t->src[0]->type != GGML_TYPE_F32) return 0;
      /* a weight broadcast over b's batches reduces its gradient over the
         third dimension only: ggml asserts b's fourth is 1 */
      if (src_needs[0] && (t->src[0]->ne[2] != t->src[1]->ne[2] || t->src[0]->ne[3] != t->src[1]->ne[3])) {
        return t->src[1]->ne[3] == 1;
      }
      return 1;
    case GGML_OP_GET_ROWS:
      return !src_needs[1];
    case GGML_OP_SOFT_MAX:
      /* the mask may not need a gradient */
      return !src_needs[1];
    case GGML_OP_UNARY:
      return unary_has_backward(ggml_get_unary_op(t));
    case GGML_OP_GLU:
      return ggml_get_glu_op(t) == GGML_GLU_OP_SWIGLU && t->src[1] != NULL;
    default:
      return 0;
  }
}

/* Sources whose gradient ggml ignores, as ggml_build_backward_expand()
   decides it: piecewise-constant unaries, copy targets, indices and
   positions. */
static int ignores_src(const struct ggml_tensor *t, int j) {
  switch (t->op) {
    case GGML_OP_IM2COL:
    case GGML_OP_IM2COL_BACK:
      return j == 0;
    case GGML_OP_UNARY: {
      enum ggml_unary_op u = ggml_get_unary_op(t);
      return j == 0 && (u == GGML_UNARY_OP_SGN || u == GGML_UNARY_OP_STEP);
    }
    case GGML_OP_CPY:
    case GGML_OP_GET_ROWS:
    case GGML_OP_GET_ROWS_BACK:
    case GGML_OP_ROPE:
      return j == 1;
    default:
      return 0;
  }
}

/* Whether the gradient node `t` hands its source j is the gradient `t`
   received, or a view of it, rather than the result of a new operation:
   a non-contiguous gradient passes on through these. */
static int passes_grad(const struct ggml_tensor *t, int j) {
  switch (t->op) {
    case GGML_OP_DUP:
    case GGML_OP_ACC:
    case GGML_OP_SUB:
      return j == 0;
    case GGML_OP_ADD:
      return j == 0 || ggml_are_same_shape(t->src[1], t);
    default:
      return 0;
  }
}

/* What ggml's backward of `t` accepts of a gradient that is not in the
   canonical layout: 2 when any (it is passed on, reshaped, or only read
   by a product), 1 when its rows are dense (it is fed to binary and unary
   kernels, which assert nb[0] is the element size), 0 when none (a
   builder asserts contiguity: scale, the reshape inside cpy and cont,
   neg, mean; or a kernel does). Read from ggml_compute_backward() and the
   CPU kernels at v1.2.0. */
static int takes_noncontiguous(const struct ggml_tensor *t, const int *src_needs) {
  switch (t->op) {
    case GGML_OP_RESHAPE:
    case GGML_OP_PERMUTE:
    case GGML_OP_TRANSPOSE:
    case GGML_OP_DUP:
    case GGML_OP_ACC:
    case GGML_OP_SUM:
    case GGML_OP_MUL_MAT:
      return 2;
    case GGML_OP_ADD:
      /* a broadcast second source's gradient is ggml_repeat_back() of
         this one, whose kernel asserts contiguous rows */
      return !src_needs[1] || ggml_are_same_shape(t->src[1], t) ? 2 : 0;
    case GGML_OP_SUB:
      /* the second source's gradient is ggml_mean(), ggml_neg() or
         ggml_repeat_back() of this one */
      return !src_needs[1] ? 2 : 0;
    case GGML_OP_MUL:
    case GGML_OP_DIV:
    case GGML_OP_SQR:
    case GGML_OP_SQRT:
    case GGML_OP_LOG:
    case GGML_OP_SIN:
    case GGML_OP_COS:
    case GGML_OP_GLU:
      return 1;
    case GGML_OP_CONCAT:
      /* each source's gradient is ggml_cont() of a view of this one, laid
         out with its strides past the first: the view takes the element
         size as the first stride */
      return 1;
    case GGML_OP_UNARY:
      switch (ggml_get_unary_op(t)) {
        case GGML_UNARY_OP_ABS:
        case GGML_UNARY_OP_RELU:
        case GGML_UNARY_OP_EXP:
        case GGML_UNARY_OP_EXPM1:
        case GGML_UNARY_OP_SOFTPLUS:
        case GGML_UNARY_OP_TANH:
          return 1;
        default:
          return 0;
      }
    default:
      return 0;
  }
}

/* Whether `t` has the canonical layout: ggml_is_contiguous() also passes
   any stride on a dimension of 1, which ggml_scale() and others assert
   against. */
static int canonical(const struct ggml_tensor *t) {
  size_t nb = ggml_type_size(t->type);
  for (int k = 0; k < GGML_MAX_DIMS; k++) {
    if (t->nb[k] != nb) return 0;
    nb *= (size_t) t->ne[k];
  }
  return 1;
}

static int index_of(struct ggml_tensor **v, int n, const struct ggml_tensor *t) {
  for (int i = 0; i < n; i++) {
    if (v[i] == t) return i;
  }
  return -1;
}

/* Refuses, before ggml sees it, a node whose backward ggml would compute
   and cannot: one that depends on a parameter (as ggml propagates that,
   ignoring the sources above) and receives a gradient from the loss.
   Flags the f32 parameters the loss depends on with ggml_set_param()
   when set_params is true, and returns their number. */
int zlm_backward_check(SEXP gptr, struct ggml_tensor *loss, int set_params) {
  zlm_graph *g = zlm_graph_from(gptr);
  size_t gsize = ZLM_GRAPH_SIZE(g);
  struct ggml_context *ctx = zlm_ggml_init(ggml_graph_overhead_custom(gsize, false), 1);
  if (ctx == NULL) zlm_raise("zulm_memory_error", R_NilValue, "Out of memory checking the backward pass.");
  struct ggml_cgraph *gf = ggml_new_graph_custom(ctx, gsize, false);
  ggml_build_forward_expand(gf, loss);
  int n = ggml_graph_n_nodes(gf);
  struct ggml_tensor **nodes = (struct ggml_tensor **) malloc((size_t) (n > 0 ? n : 1) * sizeof *nodes);
  unsigned char *needs = (unsigned char *) calloc((size_t) (n > 0 ? n : 1), 1);
  unsigned char *gets = (unsigned char *) calloc((size_t) (n > 0 ? n : 1), 1);
  struct ggml_tensor **params = (struct ggml_tensor **) malloc((size_t) (g->store->n + 1) * sizeof *params);
  if (nodes == NULL || needs == NULL || gets == NULL || params == NULL) {
    free(nodes); free(needs); free(gets); free(params);
    ggml_free(ctx);
    zlm_raise("zulm_memory_error", R_NilValue, "Out of memory checking the backward pass.");
  }
  int n_params = 0;
  for (int k = 0; k < n; k++) nodes[k] = ggml_graph_node(gf, k);
  /* parameters the loss uses, directly or through a view */
  for (int i = 0; i < g->store->n; i++) {
    struct ggml_tensor *w = g->store->tensors[i];
    if (g->store->kinds[i] != ZLM_KIND_PARAM) continue; /* states are not trained */
    int used = 0;
    for (int k = 0; k < n && !used; k++) {
      for (int j = 0; j < GGML_MAX_SRC && !used; j++) {
        used = nodes[k]->src[j] == w;
      }
    }
    if (!used) continue;
    if (w->type != GGML_TYPE_F32) {
      char name[GGML_MAX_NAME];
      snprintf(name, sizeof name, "%s", w->name);
      const char *type = zlm_type_name(w->type);
      free(nodes); free(needs); free(gets); free(params);
      ggml_free(ctx);
      zlm_raise("zulm_type_error", R_NilValue,
                "Parameter '%s' is %s; training needs f32 parameters.", name, type);
    }
    params[n_params++] = w;
  }
  /* forward: which nodes depend on a parameter */
  for (int k = 0; k < n; k++) {
    struct ggml_tensor *nd = nodes[k];
    for (int j = 0; j < GGML_MAX_SRC && !needs[k]; j++) {
      struct ggml_tensor *src = nd->src[j];
      if (src == NULL || ignores_src(nd, j)) continue;
      if (index_of(params, n_params, src) >= 0) { needs[k] = 1; break; }
      int si = index_of(nodes, k, src);
      if (si >= 0 && needs[si]) needs[k] = 1;
    }
  }
  /* backward: which nodes receive a gradient from the loss */
  if (n > 0) gets[n - 1] = 1;
  for (int k = n - 1; k >= 0; k--) {
    if (!gets[k] || !needs[k]) continue;
    for (int j = 0; j < GGML_MAX_SRC; j++) {
      struct ggml_tensor *src = nodes[k]->src[j];
      if (src == NULL || ignores_src(nodes[k], j)) continue;
      int si = index_of(nodes, k, src);
      if (si >= 0) gets[si] = 1;
    }
  }
  /* which nodes may receive a gradient that is not in the canonical
     layout (nonc), and one whose rows are not dense (rows): a
     permutation's backward permutes its gradient, and the operations of
     passes_grad() hand theirs on. A node's consumers come after it, so
     walking back from the loss settles each node before its sources. */
  unsigned char *nonc = (unsigned char *) calloc((size_t) (n > 0 ? n : 1), 3);
  if (nonc == NULL) {
    free(nodes); free(needs); free(gets); free(params);
    ggml_free(ctx);
    zlm_raise("zulm_memory_error", R_NilValue, "Out of memory.");
  }
  unsigned char *rows = nonc + (n > 0 ? n : 1);
  /* how many consumers hand each node a gradient (capped at 2): ggml sums
     a second into the first with ggml_add(), whose kernel asserts the
     first's rows are dense */
  unsigned char *count = rows + (n > 0 ? n : 1);
  /* the same for parameters, which are leaves */
  unsigned char *pinfo = (unsigned char *) calloc((size_t) (n_params > 0 ? n_params : 1), 2);
  if (pinfo == NULL) {
    free(nodes); free(needs); free(gets); free(params); free(nonc);
    ggml_free(ctx);
    zlm_raise("zulm_memory_error", R_NilValue, "Out of memory.");
  }
  unsigned char *pcount = pinfo, *prows = pinfo + (n_params > 0 ? n_params : 1);
  int bad_node = -1;
  for (int k = n - 1; k >= 0; k--) {
    if (!gets[k] || !needs[k]) continue;
    struct ggml_tensor *nd = nodes[k];
    int nc = 0, rb = 0;
    if (nd->op == GGML_OP_PERMUTE || nd->op == GGML_OP_TRANSPOSE) {
      if (nonc[k]) {
        nc = 1;
        rb = 1;
      } else {
        /* the backward permutes this node's gradient, canonical over its
           shape, back to the source's axes: source axis i is this node's
           axis ax[i], so its stride is the gradient's stride there */
        int32_t ax[4] = { 1, 0, 2, 3 };
        if (nd->op == GGML_OP_PERMUTE) memcpy(ax, nd->op_params, sizeof ax);
        size_t g[GGML_MAX_DIMS], nb = ggml_type_size(nd->type);
        for (int d = 0; d < GGML_MAX_DIMS; d++) {
          g[d] = nb;
          nb *= (size_t) nd->ne[d];
        }
        size_t want = ggml_type_size(nd->type);
        for (int i = 0; i < GGML_MAX_DIMS; i++) {
          if (g[ax[i]] != want) nc = 1;
          want *= (size_t) nd->src[0]->ne[i];
        }
        rb = g[ax[0]] != ggml_type_size(nd->type);
      }
    }
    for (int j = 0; j < GGML_MAX_SRC; j++) {
      struct ggml_tensor *src = nd->src[j];
      if (src == NULL || ignores_src(nd, j)) continue;
      int pi = index_of(params, n_params, src);
      if (pi >= 0) {
        if (pcount[pi] < 2) pcount[pi]++;
        if ((nc && rb) || (passes_grad(nd, j) && rows[k])) prows[pi] = 1;
        /* the second gradient of a parameter whose first may have
           sparse rows: the consumer that hands it is refused */
        if (pcount[pi] > 1 && prows[pi] && bad_node < 0) bad_node = k;
        continue;
      }
      int si = index_of(nodes, k, src);
      if (si < 0 || !needs[si]) continue;
      if (count[si] < 2) count[si]++;
      if (nc || (passes_grad(nd, j) && nonc[k])) nonc[si] = 1;
      if ((nc && rb) || (passes_grad(nd, j) && rows[k])) rows[si] = 1;
    }
  }
  for (int k = 0; k < n; k++) {
    if (!needs[k] || !gets[k]) continue;
    struct ggml_tensor *nd = nodes[k];
    /* ggml's copy asserts that its own gradient, and the one its source
       holds so far, are contiguous */
    int si0 = nd->src[0] != NULL ? index_of(nodes, k, nd->src[0]) : -1;
    int sn[GGML_MAX_SRC] = { 0 };
    for (int j = 0; j < GGML_MAX_SRC; j++) {
      struct ggml_tensor *src = nd->src[j];
      if (src == NULL || ignores_src(nd, j)) continue;
      int si = index_of(nodes, k, src);
      sn[j] = index_of(params, n_params, src) >= 0 || (si >= 0 && needs[si]);
    }
    int takes = takes_noncontiguous(nd, sn);
    int bad = (nonc[k] && takes == 0) || (rows[k] && (takes < 2 || count[k] > 1)) ||
              (nd->op == GGML_OP_CONT && si0 >= 0 && nonc[si0]) || k == bad_node;
    if (bad) {
      const char *desc = ggml_op_desc(nd);
      SEXP call = PROTECT(zlm_graph_call_of(gptr, nd));
      free(nodes); free(needs); free(gets); free(params); free(nonc); free(pinfo);
      ggml_free(ctx);
      SEXP extra = PROTECT(Rf_allocVector(VECSXP, 2));
      SEXP nm = PROTECT(Rf_allocVector(STRSXP, 2));
      SET_VECTOR_ELT(extra, 0, Rf_mkString(desc));
      SET_VECTOR_ELT(extra, 1, call);
      SET_STRING_ELT(nm, 0, Rf_mkChar("op"));
      SET_STRING_ELT(nm, 1, Rf_mkChar("call"));
      Rf_setAttrib(extra, R_NamesSymbol, nm);
      zlm_raise("zulm_unsupported_backward", extra,
                "%s would receive the non-contiguous gradient of a permutation (zl_permute() "
                "or zl_t()), which ggml cannot back-propagate through it.",
                desc);
    }
  }
  free(nonc);
  free(pinfo);
  for (int k = 0; k < n; k++) {
    if (!needs[k] || !gets[k]) continue;
    struct ggml_tensor *nd = nodes[k];
    int src_needs[GGML_MAX_SRC] = { 0 };
    for (int j = 0; j < GGML_MAX_SRC; j++) {
      struct ggml_tensor *src = nd->src[j];
      if (src == NULL || ignores_src(nd, j)) continue;
      int si = index_of(nodes, k, src);
      src_needs[j] = index_of(params, n_params, src) >= 0 || (si >= 0 && needs[si]);
    }
    if (!has_backward(nd, src_needs)) {
      const char *desc = ggml_op_desc(nd);
      SEXP call = PROTECT(zlm_graph_call_of(gptr, nd));
      free(nodes); free(needs); free(gets); free(params);
      ggml_free(ctx);
      SEXP extra = PROTECT(Rf_allocVector(VECSXP, 2));
      SEXP nm = PROTECT(Rf_allocVector(STRSXP, 2));
      SET_VECTOR_ELT(extra, 0, Rf_mkString(desc));
      SET_VECTOR_ELT(extra, 1, call);
      SET_STRING_ELT(nm, 0, Rf_mkChar("op"));
      SET_STRING_ELT(nm, 1, Rf_mkChar("call"));
      Rf_setAttrib(extra, R_NamesSymbol, nm);
      /* the condition's call is the R call, which R prints with the message */
      zlm_raise("zulm_unsupported_backward", extra,
                "%s has no gradient, and it lies between a parameter and the loss.", desc);
    }
  }
  if (set_params) {
    for (int i = 0; i < n_params; i++) ggml_set_param(params[i]);
  }
  free(nodes); free(needs); free(gets); free(params);
  ggml_free(ctx);
  return n_params;
}

/* ---- zl_grad(): gradients on a copy --------------------------------- */

struct grad_job {
  zlm_graph *g;
  struct ggml_tensor *loss;
  struct ggml_context *ctx;
  size_t size_f, size_b; /* the forward copy's and the backward graph's sizes */
  struct ggml_cgraph *gb;
  struct ggml_tensor *loss_copy;
  int n;
  struct ggml_tensor **params, **param_copies, **grads;
};

static void grad_body(void *data) {
  struct grad_job *j = (struct grad_job *) data;
  struct ggml_cgraph *gf = ggml_new_graph_custom(j->ctx, j->size_f, false);
  ggml_build_forward_expand(gf, j->loss);
  int n = j->n + 1;
  struct ggml_tensor *in[ZLM_MAX_GRAD_PARAMS + 1];
  struct ggml_tensor *out[ZLM_MAX_GRAD_PARAMS + 1];
  in[0] = j->loss;
  for (int i = 0; i < j->n; i++) in[i + 1] = j->params[i];
  j->gb = zlm_graph_dup(j->ctx, gf, n, in, out, (int) j->size_b, 1);
  j->loss_copy = out[0];
  ggml_set_loss(j->loss_copy);
  ggml_build_backward_expand(j->ctx, j->gb, NULL);
  for (int i = 0; i < j->n; i++) {
    j->param_copies[i] = out[i + 1];
    struct ggml_tensor *gr = ggml_graph_get_grad(j->gb, out[i + 1]);
    if (gr != NULL) {
      /* a gradient can be a view (of a permuted parameter); it is read as
         contiguous memory */
      if (!ggml_is_contiguous(gr)) {
        gr = ggml_cont(j->ctx, gr);
        ggml_build_forward_expand(j->gb, gr);
      }
      ggml_set_output(gr);
    }
    j->grads[i] = gr;
  }
}

/* zlm_grad(gptr, loss handle, names): the gradients of the loss with
   respect to the named parameters at their current values, on the inputs
   last written. */
SEXP zlm_grad(SEXP gptr, SEXP loss_h, SEXP names, SEXP threads) {
  zlm_graph *g = zlm_graph_from(gptr);
  struct ggml_tensor *loss = (struct ggml_tensor *) R_ExternalPtrAddr(loss_h);
  int n = (int) Rf_xlength(names);
  if (n > ZLM_MAX_GRAD_PARAMS) {
    zlm_raise("zulm_invalid_argument", R_NilValue, "At most %d parameters at a time.", ZLM_MAX_GRAD_PARAMS);
  }
  struct ggml_tensor *params[ZLM_MAX_GRAD_PARAMS];
  for (int i = 0; i < n; i++) {
    const char *nm = Rf_translateCharUTF8(STRING_ELT(names, i));
    params[i] = zlm_store_find(g->store, nm);
    if (params[i] == NULL) {
      zlm_raise("zulm_invalid_argument", R_NilValue, "The graph's store has no parameter \"%s\".", nm);
    }
  }
  zlm_backward_check(gptr, loss, 1);
  /* index inputs are checked as zl_forward() checks them */
  zlm_graph_check_indices(g);
  /* the copy holds the forward graph's tensors, and the backward pass adds
     at most about three per node */
  size_t size_f = ZLM_GRAPH_SIZE(g), size_b = 4 * size_f;
  struct ggml_init_params p = {
    size_b * ggml_tensor_overhead() + ggml_graph_overhead_custom(size_f, false) +
      ggml_graph_overhead_custom(size_b, true),
    NULL, true
  };
  struct grad_job j;
  memset(&j, 0, sizeof j);
  j.size_f = size_f;
  j.size_b = size_b;
  j.g = g;
  j.loss = loss;
  j.n = n;
  j.params = params;
  struct ggml_tensor *copies[ZLM_MAX_GRAD_PARAMS], *grads[ZLM_MAX_GRAD_PARAMS];
  j.param_copies = copies;
  j.grads = grads;
  j.ctx = zlm_ggml_init(p.mem_size, 1);
  if (j.ctx == NULL) zlm_raise("zulm_memory_error", R_NilValue, "Out of memory building gradients.");
  char msg[2048] = "";
  int st = zlm_guarded(grad_body, &j, msg, sizeof msg);
  if (st != ZLM_STATUS_OK) {
    ggml_free(j.ctx);
    zlm_raise(zlm_status_class(st), R_NilValue, "ggml could not build the gradients: %s", msg);
  }
  ggml_gallocr_t galloc = zlm_gallocr_new();
  if (galloc == NULL || !zlm_gallocr_reserve(galloc, j.gb)) {
    if (galloc) ggml_gallocr_free(galloc);
    ggml_free(j.ctx);
    zlm_raise("zulm_memory_error", R_NilValue, "Out of memory reserving the gradient graph.");
  }
  double bytes = (double) ggml_gallocr_get_buffer_size(galloc, 0);
  if (bytes > g->max_bytes) {
    ggml_gallocr_free(galloc);
    ggml_free(j.ctx);
    zlm_raise_memory(bytes, g->max_bytes, "The gradient graph");
  }
  if (!zlm_gallocr_alloc(galloc, j.gb)) {
    ggml_gallocr_free(galloc);
    ggml_free(j.ctx);
    zlm_raise("zulm_memory_error", R_NilValue, "Out of memory allocating the gradient graph.");
  }
  ggml_graph_reset(j.gb);
  (void) threads;
  ggml_backend_t backend = zlm_backend_new();
  if (backend == NULL) {
    ggml_gallocr_free(galloc);
    ggml_free(j.ctx);
    zlm_raise("zulm_memory_error", R_NilValue, "Out of memory starting ggml's CPU backend.");
  }
  if (!zlm_backend_register(backend)) {
    ggml_backend_free(backend);
    ggml_gallocr_free(galloc);
    ggml_free(j.ctx);
    zlm_raise("zulm_memory_error", R_NilValue, "Out of memory starting ggml's CPU backend.");
  }
  enum ggml_status status;
  int rc = zlm_backend_compute(backend, j.gb, &status);
  if (rc == ZLM_STATUS_MEMORY) {
    zlm_backend_abandon(backend);
  } else {
    zlm_backend_unregister(backend);
    ggml_backend_free(backend);
  }
  if (rc != ZLM_STATUS_OK) {
    ggml_gallocr_free(galloc);
    ggml_free(j.ctx);
    zlm_raise(zlm_status_class(rc), R_NilValue, "ggml could not compute the gradients: %s",
              rc == ZLM_STATUS_MEMORY ? "out of memory" : "its threads did not start");
  }
  if (zlm_interrupted()) {
    ggml_gallocr_free(galloc);
    ggml_free(j.ctx);
    zlm_raise("zulm_interrupt", R_NilValue, "The computation was interrupted.");
  }
  SEXP out = PROTECT(Rf_allocVector(VECSXP, n + 1));
  if (status == GGML_STATUS_SUCCESS) {
    SEXP lv = Rf_allocVector(REALSXP, 1);
    SET_VECTOR_ELT(out, 0, lv);
    zlm_read_values(j.loss_copy, REAL(lv));
    for (int i = 0; i < n; i++) {
      SEXP v = Rf_allocVector(REALSXP, (R_xlen_t) ggml_nelements(params[i]));
      SET_VECTOR_ELT(out, i + 1, v);
      if (grads[i] != NULL) {
        zlm_read_values(grads[i], REAL(v));
      } else {
        memset(REAL(v), 0, (size_t) ggml_nelements(params[i]) * sizeof(double));
      }
    }
  }
  ggml_gallocr_free(galloc);
  ggml_free(j.ctx);
  if (status != GGML_STATUS_SUCCESS) {
    zlm_raise("zulm_internal_error", R_NilValue, "ggml failed to compute the gradients (status %d).", (int) status);
  }
  UNPROTECT(1);
  return out;
}

/* ---- the trainer: ggml-opt -------------------------------------------- */

static SEXP trainer_tag(void) {
  static SEXP tag = NULL;
  if (tag == NULL) tag = Rf_install("zlm_trainer");
  return tag;
}

static void trainer_free(zlm_trainer *t) {
  if (t == NULL) return;
  zlm_live_add(-t->bytes_live);
  if (t->opt) ggml_opt_free(t->opt);
  if (t->ctx_opt) ggml_free(t->ctx_opt);
  if (t->sched) ggml_backend_sched_free(t->sched);
  if (t->backend && t->failed) {
    /* its work buffer may have been freed by the failed step */
    zlm_backend_abandon(t->backend);
  } else if (t->backend) {
    zlm_backend_unregister(t->backend);
    ggml_backend_free(t->backend);
  }
  free(t);
}

static void trainer_finalize(SEXP x) {
  trainer_free((zlm_trainer *) R_ExternalPtrAddr(x));
  R_ClearExternalPtr(x);
}

static zlm_trainer *trainer_from(SEXP x) {
  zlm_trainer *t = (zlm_trainer *) zlm_ptr(x, trainer_tag(), "trainer");
  if (t->failed) {
    zlm_raise("zulm_stale_error", R_NilValue,
              "This trainer ran out of memory during a step and cannot be used; create another with zl_trainer().");
  }
  return t;
}

static struct ggml_opt_optimizer_params trainer_pars(void *ud) {
  return ((zlm_trainer *) ud)->pars;
}

struct opt_job {
  zlm_trainer *t;
  struct ggml_opt_params params;
};

static void opt_init_body(void *data) {
  struct opt_job *j = (struct opt_job *) data;
  j->t->opt = ggml_opt_init(j->params);
}

/* ---- the size of ggml-opt's training graphs ---------------------------- */

/* ggml-opt builds its forward, gradient and optimiser graphs at
   GGML_DEFAULT_GRAPH_SIZE nodes, and before each step copies the one it
   runs into a context of as many tensors; it asserts when a graph is
   larger, so a trainer is refused before ggml_opt_init() when one would
   be (design §6.2). opt_size_body() builds the same graphs, as
   ggml_opt_build() builds them, on a copy and at a size they cannot
   outgrow: it counts their nodes and leaves, and the tensors ggml-opt
   creates in its compute context. Keep it in step with ggml_opt_build() (src/ggml/src/ggml-opt.cpp,
   patch P12's gradient clipping included). */
struct opt_size_job {
  zlm_graph *g;
  struct ggml_tensor *loss;
  int adamw, period;
  struct ggml_context *ctx;   /* the copy, and what ggml-opt makes in ctx_compute */
  struct ggml_context *ctx2;  /* what it makes in its static and CPU contexts */
  size_t size_f, size;
  int need;                   /* the largest graph's nodes and leaves */
  int n_tensors;              /* the tensors made in ctx_compute */
  struct ggml_tensor **accs, **mom; /* per node of gf: accumulators, moments */
};

static int count_tensors(struct ggml_context *ctx) {
  int n = 0;
  for (struct ggml_tensor *t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) n++;
  return n;
}

/* ggml-opt copies the graph it runs into a context of GGML_DEFAULT_GRAPH_SIZE
   tensors (ggml_opt_alloc()), one per node and per leaf */
static int graph_need(const struct ggml_cgraph *gr) {
  return gr->n_nodes + gr->n_leafs;
}

static void opt_size_body(void *data) {
  struct opt_size_job *j = (struct opt_size_job *) data;
  struct ggml_cgraph *g0 = ggml_new_graph_custom(j->ctx, j->size_f, false);
  ggml_build_forward_expand(g0, j->loss);
  struct ggml_tensor *in[1] = { j->loss }, *out[1];
  /* ggml-opt's gf: the outputs' graph, then the loss over them */
  struct ggml_cgraph *gf = zlm_graph_dup(j->ctx, g0, 1, in, out, (int) j->size, 1);
  int before = count_tensors(j->ctx);
  struct ggml_tensor *loss = ggml_sum(j->ctx2, out[0]);
  ggml_set_output(loss);
  ggml_set_loss(loss);
  ggml_build_forward_expand(gf, loss);
  int need = graph_need(gf);
  int n = gf->n_nodes;
  int accumulate = j->period != 1;
  struct ggml_tensor **accs = j->accs, **mom = j->mom;
  for (int i = 0; i < n; i++) {
    struct ggml_tensor *node = gf->nodes[i];
    int param = (node->flags & GGML_TENSOR_FLAG_PARAM) != 0;
    if ((accumulate && param) || (node->flags & GGML_TENSOR_FLAG_LOSS)) {
      accs[i] = ggml_new_tensor(j->ctx2, GGML_TYPE_F32, GGML_MAX_DIMS, node->ne);
    }
    if (j->adamw && param) {
      mom[2 * i] = ggml_new_tensor(j->ctx2, GGML_TYPE_F32, GGML_MAX_DIMS, node->ne);
      mom[2 * i + 1] = ggml_new_tensor(j->ctx2, GGML_TYPE_F32, GGML_MAX_DIMS, node->ne);
    }
  }
  struct ggml_cgraph *gb_grad = ggml_graph_dup(j->ctx, gf, true);
  ggml_build_backward_expand(j->ctx, gb_grad, accs);
  if (graph_need(gb_grad) > need) need = graph_need(gb_grad);
  struct ggml_cgraph *gb_opt = ggml_graph_dup(j->ctx, gb_grad, true);
  struct ggml_tensor *step_params = ggml_new_tensor_1d(j->ctx2, GGML_TYPE_F32, j->adamw ? 7 : 2);
  struct ggml_tensor *clip = ggml_new_tensor_1d(j->ctx2, GGML_TYPE_F32, 1);
  ggml_set_input(step_params);
  ggml_set_input(clip);
  struct ggml_tensor *sumsq = NULL;
  for (int i = n - 1; i >= 0; i--) {
    struct ggml_tensor *node = gb_opt->nodes[i];
    struct ggml_tensor *grad = ggml_graph_get_grad(gb_opt, node);
    if (grad && (node->flags & GGML_TENSOR_FLAG_PARAM)) {
      if (!ggml_is_contiguous(grad) || grad->nb[0] != ggml_type_size(grad->type)) grad = ggml_cont(j->ctx, grad);
      struct ggml_tensor *s = ggml_sum(j->ctx, ggml_sqr(j->ctx, grad));
      sumsq = sumsq ? ggml_add(j->ctx, sumsq, s) : s;
    }
  }
  struct ggml_tensor *scale = NULL;
  if (sumsq) {
    struct ggml_tensor *norm = ggml_sqrt(j->ctx, sumsq);
    struct ggml_tensor *excess = ggml_relu(j->ctx, ggml_sub(j->ctx, norm, clip));
    scale = ggml_div(j->ctx, clip, ggml_add(j->ctx, clip, excess));
  }
  for (int i = n - 1; i >= 0; i--) {
    struct ggml_tensor *node = gb_opt->nodes[i];
    struct ggml_tensor *grad = ggml_graph_get_grad(gb_opt, node);
    if (grad && (node->flags & GGML_TENSOR_FLAG_PARAM)) {
      if (scale) {
        int dense = ggml_is_contiguous(grad) && grad->nb[0] == ggml_type_size(grad->type);
        grad = ggml_mul(j->ctx, dense ? grad : ggml_cont(j->ctx, grad), scale);
      }
      struct ggml_tensor *st = j->adamw
                                 ? ggml_opt_step_adamw(j->ctx, node, grad, mom[2 * i], mom[2 * i + 1], step_params)
                                 : ggml_opt_step_sgd(j->ctx, node, grad, step_params);
      ggml_build_forward_expand(gb_opt, st);
    }
  }
  if (graph_need(gb_opt) > need) need = graph_need(gb_opt);
  j->need = need;
  j->n_tensors = count_tensors(j->ctx) - before;
}

/* Returns the tensors ggml-opt will make in its compute context, or
   raises zulm_invalid_argument when its graphs would outgrow
   GGML_DEFAULT_GRAPH_SIZE. */
static int trainer_size_check(zlm_graph *g, struct ggml_tensor *loss, int n_params, int adamw, int period) {
  struct opt_size_job j;
  memset(&j, 0, sizeof j);
  j.g = g;
  j.loss = loss;
  j.adamw = adamw;
  j.period = period;
  j.size_f = ZLM_GRAPH_SIZE(g);
  /* room the graphs cannot outgrow: the backward pass adds a few nodes
     per node (a product with a parameter on both sides, five), and the
     optimiser about eight per parameter; the contexts hold metadata only */
  j.size = 8 * j.size_f + 8 * (size_t) n_params + 64;
  size_t n_t = j.size_f + 2 * j.size;
  struct ggml_init_params p = {
    n_t * ggml_tensor_overhead() + ggml_graph_overhead_custom(j.size_f, false) +
      3 * ggml_graph_overhead_custom(j.size, true),
    NULL, true
  };
  j.ctx = zlm_ggml_init(p.mem_size, 1);
  j.ctx2 = zlm_ggml_init((4 * (size_t) j.size_f + 16) * ggml_tensor_overhead(), 1);
  /* gf holds the forward graph's nodes and the loss */
  j.accs = (struct ggml_tensor **) calloc(j.size_f + 1, sizeof *j.accs);
  j.mom = (struct ggml_tensor **) calloc(2 * (j.size_f + 1), sizeof *j.mom);
  if (j.ctx == NULL || j.ctx2 == NULL || j.accs == NULL || j.mom == NULL) {
    if (j.ctx) ggml_free(j.ctx);
    if (j.ctx2) ggml_free(j.ctx2);
    free(j.accs);
    free(j.mom);
    zlm_raise("zulm_memory_error", R_NilValue, "Out of memory sizing the training graphs.");
  }
  char msg[2048] = "";
  int st = zlm_guarded(opt_size_body, &j, msg, sizeof msg);
  ggml_free(j.ctx);
  ggml_free(j.ctx2);
  free(j.accs);
  free(j.mom);
  if (st != ZLM_STATUS_OK) {
    zlm_raise(zlm_status_class(st), R_NilValue, "ggml could not size the training graphs: %s", msg);
  }
  if (j.need > GGML_DEFAULT_GRAPH_SIZE) {
    SEXP extra = PROTECT(Rf_allocVector(VECSXP, 2));
    SEXP nm = PROTECT(Rf_allocVector(STRSXP, 2));
    SET_VECTOR_ELT(extra, 0, Rf_ScalarInteger(j.need));
    SET_VECTOR_ELT(extra, 1, Rf_ScalarInteger(GGML_DEFAULT_GRAPH_SIZE));
    SET_STRING_ELT(nm, 0, Rf_mkChar("nodes"));
    SET_STRING_ELT(nm, 1, Rf_mkChar("limit"));
    Rf_setAttrib(extra, R_NamesSymbol, nm);
    zlm_raise("zulm_invalid_argument", extra,
              "Training this graph needs %d graph nodes (operations and leaves); ggml-opt holds at "
              "most %d. Use fewer operations between the parameters and the loss.",
              j.need, GGML_DEFAULT_GRAPH_SIZE);
  }
  return j.n_tensors;
}

/* zlm_trainer_new(gptr, loss handle, optimizer, pars, accumulate, clip,
   threads): pars = c(lr, beta1, beta2, eps, weight_decay). */
SEXP zlm_trainer_new(SEXP gptr, SEXP loss_h, SEXP optimizer, SEXP pars, SEXP accumulate,
                     SEXP clip, SEXP threads) {
  zlm_graph *g = zlm_graph_from(gptr);
  struct ggml_tensor *loss = (struct ggml_tensor *) R_ExternalPtrAddr(loss_h);
  if (g->n_in < 1) {
    zlm_raise("zulm_invalid_argument", R_NilValue, "A graph to train needs at least one input.");
  }
  int n_params = zlm_backward_check(gptr, loss, 1);
  if (n_params == 0) {
    zlm_raise("zulm_invalid_argument", R_NilValue, "The loss depends on no parameter of the store.");
  }
  /* parameters, two AdamW moments and an accumulator, against the cap */
  double need = 4.0 * g->store->bytes;
  if (need > g->max_bytes) {
    zlm_raise_memory(need, g->max_bytes, "Training (parameters, gradients and optimiser state)");
  }
  int adamw = strcmp(CHAR(STRING_ELT(optimizer, 0)), "adamw") == 0;
  int n_compute = trainer_size_check(g, loss, n_params, adamw, Rf_asInteger(accumulate));
  zlm_trainer *t = (zlm_trainer *) calloc(1, sizeof *t);
  if (t == NULL) zlm_raise("zulm_memory_error", R_NilValue, "Out of memory creating a trainer.");
  SEXP tptr = PROTECT(R_MakeExternalPtr(t, trainer_tag(), gptr));
  R_RegisterCFinalizerEx(tptr, trainer_finalize, TRUE);
  t->g = g;
  t->loss = loss;
  const double *pp = REAL(pars);
  t->adamw = adamw;
  t->accumulate = Rf_asInteger(accumulate);
  t->pars = ggml_opt_get_default_optimizer_params(NULL);
  t->pars.adamw.alpha = (float) pp[0];
  t->pars.adamw.beta1 = (float) pp[1];
  t->pars.adamw.beta2 = (float) pp[2];
  t->pars.adamw.eps = (float) pp[3];
  t->pars.adamw.wd = (float) pp[4];
  t->pars.sgd.alpha = (float) pp[0];
  t->pars.sgd.wd = (float) pp[4];
  t->pars.clip = (float) Rf_asReal(clip);
  t->base_lr = (float) pp[0];
  t->backend = zlm_backend_new();
  if (t->backend == NULL) zlm_raise("zulm_memory_error", R_NilValue, "Out of memory starting ggml's CPU backend.");
  if (!zlm_backend_register(t->backend)) {
    ggml_backend_free(t->backend);
    t->backend = NULL;
    zlm_raise("zulm_memory_error", R_NilValue, "Out of memory starting ggml's CPU backend.");
  }
  (void) threads;
  int rc = zlm_prepare_backend(t->backend);
  if (rc != ZLM_STATUS_OK) {
    zlm_raise(zlm_status_class(rc), R_NilValue, "ggml's thread pool could not start.");
  }
  /* ggml-opt duplicates every training graph at the forward graph's size,
     GGML_DEFAULT_GRAPH_SIZE, so no graph the scheduler sees is larger; the
     scheduler's tables and its reserve for splits grow with this size */
  t->sched = zlm_sched_new(&t->backend, GGML_DEFAULT_GRAPH_SIZE);
  if (t->sched == NULL) zlm_raise("zulm_memory_error", R_NilValue, "Out of memory creating a scheduler.");
  struct opt_job j;
  j.t = t;
  j.params = ggml_opt_default_params(t->sched, GGML_OPT_LOSS_TYPE_SUM);
  /* a context of the trainer's own for ggml-opt's gradients and steps:
     its graphs are GGML_DEFAULT_GRAPH_SIZE nodes, three of them, and the
     tensors the backward pass and the optimiser add, as counted above */
  size_t n_opt = (size_t) n_compute + 16;
  if (n_opt < (size_t) 4 * GGML_DEFAULT_GRAPH_SIZE) n_opt = (size_t) 4 * GGML_DEFAULT_GRAPH_SIZE;
  t->ctx_opt = zlm_ggml_init(n_opt * ggml_tensor_overhead() + 3 * ggml_graph_overhead_custom(GGML_DEFAULT_GRAPH_SIZE, true), 1);
  if (t->ctx_opt == NULL) zlm_raise("zulm_memory_error", R_NilValue, "Out of memory creating a trainer.");
  j.params.ctx_compute = t->ctx_opt;
  j.params.inputs = g->in[0];
  j.params.outputs = loss;
  j.params.build_type = GGML_OPT_BUILD_TYPE_OPT;
  j.params.opt_period = Rf_asInteger(accumulate);
  j.params.get_opt_pars = trainer_pars;
  j.params.get_opt_pars_ud = t;
  j.params.optimizer = adamw ? GGML_OPT_OPTIMIZER_TYPE_ADAMW : GGML_OPT_OPTIMIZER_TYPE_SGD;
  char msg[2048] = "";
  int st = zlm_guarded(opt_init_body, &j, msg, sizeof msg);
  if (st != ZLM_STATUS_OK || t->opt == NULL) {
    zlm_raise(zlm_status_class(st), R_NilValue, "ggml-opt could not build the training graphs: %s",
              msg[0] ? msg : "unknown error");
  }
  /* what the trainer reserves: ggml-opt's context, the scheduler's buffer,
     which ggml reports, and the scheduler's own reserve for splits, which
     it does not (graph size x GGML_SCHED_MAX_SPLIT_INPUTS x 2 tensors, as
     ggml_backend_sched_new() computes it; 5 MB with the 4 Makevars sets),
     and ggml-opt's other tables, about 1 MB */
  t->bytes_live = 1.0 * 1024 * 1024 + (double) ggml_get_mem_size(t->ctx_opt) +
                  (double) ggml_backend_sched_get_buffer_size(t->sched, t->backend) +
                  (double) GGML_DEFAULT_GRAPH_SIZE * GGML_SCHED_MAX_SPLIT_INPUTS * 2 * sizeof(struct ggml_tensor) +
                  (double) ggml_graph_overhead_custom(GGML_DEFAULT_GRAPH_SIZE, false);
  zlm_live_add(t->bytes_live);
  UNPROTECT(1);
  return tptr;
}

static void step_body(void *data) {
  zlm_trainer *t = (zlm_trainer *) data;
  ggml_opt_alloc(t->opt, true);
  ggml_opt_eval(t->opt, NULL);
}

/* One evaluation with a backward pass: a gradient step every `accumulate`
   calls. Returns the loss of this call. */
SEXP zlm_trainer_step(SEXP tptr, SEXP lr) {
  zlm_trainer *t = trainer_from(tptr);
  zlm_graph_check_indices(t->g);
  float a = (float) Rf_asReal(lr);
  t->pars.adamw.alpha = a;
  t->pars.sgd.alpha = a;
  /* draws in the graph use this step's number, 1 for the first */
  t->g->step = (int64_t) t->evals + 1;
  int rc = zlm_prepare_backend(t->backend);
  if (rc != ZLM_STATUS_OK) zlm_raise(zlm_status_class(rc), R_NilValue, "ggml's thread pool could not start.");
  char msg[256];
  rc = zlm_guarded_alloc(step_body, t, msg, sizeof msg);
  if (rc != ZLM_STATUS_OK) {
    /* ggml-opt's graphs, buffers and the backend's work buffer are in an
       unknown state: the trainer is not used again */
    t->failed = 1;
    zlm_raise(zlm_status_class(rc), R_NilValue,
              "The step ran out of memory; the trainer cannot be used again.");
  }
  t->evals += 1;
  /* as ggml-opt counts opt_i, which zl_reset() leaves as it is */
  t->period_i = (t->period_i + 1) % t->accumulate;
  if (zlm_interrupted()) {
    zlm_raise("zulm_interrupt", R_NilValue,
              "The step was interrupted; the optimiser's state is now undefined: call zl_reset().");
  }
  struct ggml_tensor *l = ggml_opt_loss(t->opt);
  float v = 0;
  ggml_backend_tensor_get(l, &v, 0, sizeof v);
  return Rf_ScalarReal((double) v);
}

SEXP zlm_trainer_reset(SEXP tptr) {
  zlm_trainer *t = trainer_from(tptr);
  ggml_opt_reset(t->opt, true);
  t->evals = 0;
  return R_NilValue;
}

SEXP zlm_trainer_evals(SEXP tptr) {
  return Rf_ScalarReal(trainer_from(tptr)->evals);
}

/* ---- the trainer's state (design §6.6, patch P12) ---------------------- */

/* The trainer-state file's format; zl_trainer_load() refuses others. */
#define ZLM_OPT_VERSION 1

/* Refuses what a trainer-state file cannot hold: a save or load inside an
   accumulation period, whose partial gradients are not saved, and a
   parameter whose moments' names would not fit or would be ambiguous. */
static void trainer_state_check(const zlm_trainer *t, const char *what) {
  if (t->period_i != 0) {
    zlm_raise("zulm_invalid_argument", R_NilValue,
              "The trainer is %d of %d batches into an accumulation period; %s between updates.",
              t->period_i, t->accumulate, what);
  }
  const zlm_store *s = t->g->store;
  for (int i = 0; i < s->n; i++) {
    if (s->kinds[i] != ZLM_KIND_PARAM) continue;
    const char *nm = s->tensors[i]->name;
    if (zlm_is_opt_tensor(nm)) {
      zlm_raise("zulm_invalid_argument", R_NilValue,
                "The parameter name \"%s\" is reserved for optimiser state.", nm);
    }
    if (strlen(nm) + ZLM_OPT_PREFIX_LEN >= GGML_MAX_NAME) {
      zlm_raise("zulm_invalid_argument", R_NilValue,
                "The parameter name \"%s\" is too long for its optimiser state: at most %d bytes.", nm,
                GGML_MAX_NAME - 1 - ZLM_OPT_PREFIX_LEN);
    }
  }
}

static void trainer_kv(struct gguf_context *g, void *ud) {
  const zlm_trainer *t = (const zlm_trainer *) ud;
  gguf_set_val_i32(g, ZLM_OPT_VERSION_KEY, ZLM_OPT_VERSION);
  gguf_set_val_str(g, "zulm.opt.type", t->adamw ? "adamw" : "sgd");
  gguf_set_val_i32(g, "zulm.opt.accumulate", t->accumulate);
  gguf_set_val_i64(g, "zulm.opt.steps", (int64_t) t->evals);
  gguf_set_val_i64(g, "zulm.opt.iter", ggml_opt_iter(t->opt));
  gguf_set_val_f32(g, "zulm.opt.lr", t->base_lr);
  gguf_set_val_f32(g, "zulm.opt.beta1", t->adamw ? t->pars.adamw.beta1 : 0.0f);
  gguf_set_val_f32(g, "zulm.opt.beta2", t->adamw ? t->pars.adamw.beta2 : 0.0f);
  gguf_set_val_f32(g, "zulm.opt.eps", t->adamw ? t->pars.adamw.eps : 0.0f);
  gguf_set_val_f32(g, "zulm.opt.weight_decay", t->pars.adamw.wd);
  gguf_set_val_f32(g, "zulm.opt.clip_norm", t->pars.clip);
}

/* zl_trainer_save(): the store's parameters as zl_save() writes them in
   f32, each trained parameter's AdamW moments, and the counts and
   settings trainer_kv() writes. */
SEXP zlm_trainer_save(SEXP tptr, SEXP path, SEXP max_bytes) {
  zlm_trainer *t = trainer_from(tptr);
  trainer_state_check(t, "save it");
  zlm_store *s = t->g->store;
  const char *fname = Rf_translateCharUTF8(STRING_ELT(path, 0));
  /* tensor headers for the moments, named for the file; their data stays
     in ggml-opt's buffer, which is host memory */
  struct ggml_tensor *extra = (struct ggml_tensor *) R_alloc((size_t) (2 * s->n + 1), sizeof *extra);
  int *ranks = (int *) R_alloc((size_t) (2 * s->n + 1), sizeof(int));
  int n_extra = 0;
  for (int i = 0; i < s->n; i++) {
    struct ggml_tensor *p = s->tensors[i];
    if (s->kinds[i] != ZLM_KIND_PARAM) continue;
    struct ggml_tensor *mv[2] = { ggml_opt_grad_m(t->opt, p), ggml_opt_grad_v(t->opt, p) };
    const char *prefix[2] = { ZLM_OPT_M_PREFIX, ZLM_OPT_V_PREFIX };
    for (int k = 0; k < 2; k++) {
      if (mv[k] == NULL) continue;
      char nm[GGML_MAX_NAME];
      snprintf(nm, sizeof nm, "%s%s", prefix[k], p->name);
      extra[n_extra] = *mv[k];
      ggml_set_name(&extra[n_extra], nm);
      ranks[n_extra] = s->ranks[i];
      n_extra++;
    }
  }
  zlm_store_write(s, fname, GGML_TYPE_F32, R_NilValue, Rf_asReal(max_bytes), trainer_kv, t, extra, ranks,
                  n_extra);
  return R_NilValue;
}

static int same_shape(const struct ggml_tensor *a, const struct ggml_tensor *b) {
  for (int k = 0; k < GGML_MAX_DIMS; k++) {
    if (a->ne[k] != b->ne[k]) return 0;
  }
  return 1;
}

/* f32 values of `src` into the store tensor `dst`, in its own type: exact
   for values that came from that type */
static void copy_param(struct ggml_tensor *dst, const struct ggml_tensor *src) {
  int64_t n = ggml_nelements(dst);
  const float *v = (const float *) src->data;
  switch (dst->type) {
    case GGML_TYPE_F32: memcpy(dst->data, v, (size_t) n * sizeof(float)); break;
    case GGML_TYPE_F16: ggml_fp32_to_fp16_row(v, (ggml_fp16_t *) dst->data, n); break;
    case GGML_TYPE_BF16: ggml_fp32_to_bf16_row(v, (ggml_bf16_t *) dst->data, n); break;
    default: break;
  }
}

/* zl_trainer_load(), after R has read the file with zl_load()'s reader
   into the store `sptr`, moments included, and checked its settings:
   checks the parameters and moments against the trainer's, then copies
   them in, and sets the step counts. Nothing changes until every check
   has passed. */
SEXP zlm_trainer_restore(SEXP tptr, SEXP sptr, SEXP steps, SEXP iter) {
  zlm_trainer *t = trainer_from(tptr);
  zlm_store *f = zlm_store_from(sptr);
  trainer_state_check(t, "load into it");
  double st = Rf_asReal(steps), it = Rf_asReal(iter);
  if (!(st >= 0) || st != floor(st) || st > 9.007199254740992e15 || !(it >= 1) || it != floor(it) ||
      it > 9.007199254740992e15) {
    zlm_raise("zulm_file_error", R_NilValue, "The file's step counts are not valid.");
  }
  zlm_store *s = t->g->store;
  int n_params = 0, n_moments = 0, n_file = 0, n_file_moments = 0;
  for (int i = 0; i < f->n; i++) {
    if (zlm_is_opt_tensor(f->tensors[i]->name)) n_file_moments++;
    else n_file++;
    if (f->tensors[i]->type != GGML_TYPE_F32) {
      zlm_raise("zulm_internal_error", R_NilValue, "The file was not read as f32.");
    }
  }
  for (int i = 0; i < s->n; i++) {
    struct ggml_tensor *p = s->tensors[i];
    if (s->kinds[i] != ZLM_KIND_PARAM) continue;
    n_params++;
    const struct ggml_tensor *q = zlm_store_find(f, p->name);
    if (q == NULL) {
      zlm_raise("zulm_invalid_argument", R_NilValue, "The file has no parameter \"%s\".", p->name);
    }
    if (!same_shape(p, q)) {
      zlm_raise("zulm_shape_error", R_NilValue,
                "The parameter \"%s\" has dimensions %lld x %lld x %lld x %lld in the file and "
                "%lld x %lld x %lld x %lld in the trainer.",
                p->name, (long long) q->ne[0], (long long) q->ne[1], (long long) q->ne[2], (long long) q->ne[3],
                (long long) p->ne[0], (long long) p->ne[1], (long long) p->ne[2], (long long) p->ne[3]);
    }
    struct ggml_tensor *mv[2] = { ggml_opt_grad_m(t->opt, p), ggml_opt_grad_v(t->opt, p) };
    const char *prefix[2] = { ZLM_OPT_M_PREFIX, ZLM_OPT_V_PREFIX };
    for (int k = 0; k < 2; k++) {
      char nm[GGML_MAX_NAME];
      snprintf(nm, sizeof nm, "%s%s", prefix[k], p->name);
      const struct ggml_tensor *fm = zlm_store_find(f, nm);
      if (mv[k] == NULL && fm != NULL) {
        zlm_raise("zulm_invalid_argument", R_NilValue,
                  "The file holds optimiser state for \"%s\", which the trainer does not train.", p->name);
      }
      if (mv[k] != NULL && (fm == NULL || !same_shape(mv[k], fm))) {
        zlm_raise("zulm_file_error", R_NilValue, "The file lacks the optimiser state of \"%s\".", p->name);
      }
      if (mv[k] != NULL) n_moments++;
    }
  }
  if (n_file != n_params) {
    zlm_raise("zulm_invalid_argument", R_NilValue,
              "The file holds %d parameters and the trainer's store %d.", n_file, n_params);
  }
  if (n_file_moments != n_moments) {
    zlm_raise("zulm_invalid_argument", R_NilValue,
              "The file holds optimiser state for parameters the trainer does not train.");
  }
  /* every check has passed: copy */
  for (int i = 0; i < s->n; i++) {
    struct ggml_tensor *p = s->tensors[i];
    if (s->kinds[i] != ZLM_KIND_PARAM) continue;
    copy_param(p, zlm_store_find(f, p->name));
    struct ggml_tensor *mv[2] = { ggml_opt_grad_m(t->opt, p), ggml_opt_grad_v(t->opt, p) };
    const char *prefix[2] = { ZLM_OPT_M_PREFIX, ZLM_OPT_V_PREFIX };
    for (int k = 0; k < 2; k++) {
      if (mv[k] == NULL) continue;
      char nm[GGML_MAX_NAME];
      snprintf(nm, sizeof nm, "%s%s", prefix[k], p->name);
      const struct ggml_tensor *fm = zlm_store_find(f, nm);
      ggml_backend_tensor_set(mv[k], fm->data, 0, ggml_nbytes(mv[k]));
    }
  }
  ggml_opt_set_iter(t->opt, (int64_t) it);
  t->evals = st;
  return R_NilValue;
}

/* For the tests: a parameter's AdamW moments as read through P12 (NULL
   under SGD), and ggml-opt's step count. */
SEXP zlm_trainer_opt_state(SEXP tptr, SEXP name) {
  zlm_trainer *t = trainer_from(tptr);
  struct ggml_tensor *p = zlm_store_find(t->g->store, Rf_translateCharUTF8(STRING_ELT(name, 0)));
  if (p == NULL) zlm_raise("zulm_invalid_argument", R_NilValue, "No such parameter.");
  SEXP out = PROTECT(Rf_allocVector(VECSXP, 3));
  struct ggml_tensor *mv[2] = { ggml_opt_grad_m(t->opt, p), ggml_opt_grad_v(t->opt, p) };
  for (int k = 0; k < 2; k++) {
    if (mv[k] == NULL) continue;
    int64_t n = ggml_nelements(mv[k]);
    SEXP v = Rf_allocVector(REALSXP, (R_xlen_t) n);
    SET_VECTOR_ELT(out, k, v);
    float *buf = (float *) R_alloc((size_t) n, sizeof(float));
    ggml_backend_tensor_get(mv[k], buf, 0, (size_t) n * sizeof(float));
    for (int64_t i = 0; i < n; i++) REAL(v)[i] = buf[i];
  }
  SET_VECTOR_ELT(out, 2, Rf_ScalarReal((double) ggml_opt_iter(t->opt)));
  UNPROTECT(1);
  return out;
}

SEXP zlm_trainer_free_(SEXP tptr) {
  trainer_free((zlm_trainer *) zlm_ptr(tptr, trainer_tag(), "trainer"));
  R_ClearExternalPtr(tptr);
  return R_NilValue;
}
