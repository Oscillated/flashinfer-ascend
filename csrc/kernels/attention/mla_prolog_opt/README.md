# mla_prolog_opt

Ascend 950 CATLASS Python implementation of MLA Prolog for the profiled MXFP8 scene (`weight_quant_mode=3`, packed 656-byte KV cache).

The public entry is `src/mla_prolog.py::run`. Pass `weight_layout=1` for the profiled format 29 weights or a contiguous four-dimensional packed carrier. The three weights use ND E8M0 scale tensors. MX GEMM uses a K tile of 256 and two L1 buffers. MM3 retains the quantized query in L1 for enabled short-token shapes.

`query_layout=0` returns separate BF16 query-nope and query-rope tensors. `query_layout=1` writes the 576-wide merged output in the MIX launch. The kernel writes the 656-byte cache records at the supplied indices and leaves negative indices untouched.

The SHA-256 of the delivered source is in `solution.json`. The precision shards are under `evidence/final/`, with changes and rejected experiments in `ITERATIONS.md`.
