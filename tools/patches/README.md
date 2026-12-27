# Patches to ggml

`tools/vendor-ggml` applies every `*.patch` here, in name order, to the
pinned upstream tag; `src/ggml/VERSION` and `zulm_info()$ggml_patches`
list them. Each file's header names its upstream pull request (design
§9.3). A test fails if a re-vendoring drops one.

| File | Design | What | Upstream pull request |
| --- | --- | --- | --- |
| `p02-sub-div-broadcast-backward.patch` | P2 | `SUB` and `DIV` backward reduce a broadcast operand's gradient | issue [ggml#1663](https://github.com/ggml-org/ggml/issues/1663) |
| `p07-opt-global-norm-clipping.patch` | P7 | global-norm gradient clipping in `ggml-opt` | not opened yet |
| `p08-c23-static-assert.patch` | P8 | no `static_assert` macro under C23 | issue [ggml#1662](https://github.com/ggml-org/ggml/issues/1662) |
| `p10-function-pointer-types.patch` | P10 | type-table functions called through their own types | issue [ggml#1661](https://github.com/ggml-org/ggml/issues/1661) |
| `p12-opt-state-accessors.patch` | P12 | optimiser state accessors in `ggml-opt`, for exact resumption | issue [ggml#1716](https://github.com/ggml-org/ggml/issues/1716) |
| `p13-out-prod-rows.patch` | P13 | four rows at once in `OUT_PROD`, the gradient of a matrix product; same bits, faster | pull request [llama.cpp#36018](https://github.com/ggml-org/llama.cpp/pull/36018) |

Each applies, in order and without an offset, to the pinned tag after
the diagnostic pragmas are stripped; `tools/vendor-ggml` fails if one
leaves a `.orig` backup.

P1 (`MEAN` backward repeats the scaled gradient) was dropped on
2026-11-15: ggml v1.0.0 contains the same fix upstream.

P9 (a GGUF tensor type checked before it becomes a `ggml_type`) and P11
(the same for a key's type) were dropped on 2026-12-04, with the move
to ggml v1.2.0: upstream reads both types into an `int32_t` and checks
the range first ([ggml#1660](https://github.com/ggml-org/ggml/issues/1660)
is closed). P2 and P10 were re-anchored to v1.2.0's line numbers.
