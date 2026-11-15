#pragma once

/* Written by tools/vendor-ggml; replaces upstream's ggml-version.h.in. */
#define GGML_VERSION "1.0.0"
#define GGML_COMMIT  "417a024b4fb6bc3116d41af7c067166a039bdf12"
/* The tools/patches/ files applied, comma-separated (design §9.3). */
#define ZULM_GGML_PATCHES "p02-sub-div-broadcast-backward.patch,p07-opt-global-norm-clipping.patch,p08-c23-static-assert.patch,p09-gguf-type-range.patch,p10-function-pointer-types.patch,p11-gguf-key-type-range.patch"
