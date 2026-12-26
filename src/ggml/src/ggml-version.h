#pragma once

/* Written by tools/vendor-ggml; replaces upstream's ggml-version.h.in. */
#define GGML_VERSION "1.2.0"
#define GGML_COMMIT  "4b326040f9303c302abf1ab9703261be2286b167"
#define GGML_VERSION_MAJOR (1)
#define GGML_VERSION_MINOR (2)
#define GGML_VERSION_PATCH (0)
/* The tools/patches/ files applied, comma-separated (design §9.3). */
#define ZULM_GGML_PATCHES "p02-sub-div-broadcast-backward.patch,p07-opt-global-norm-clipping.patch,p08-c23-static-assert.patch,p10-function-pointer-types.patch,p12-opt-state-accessors.patch,p13-out-prod-rows.patch"
