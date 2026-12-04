# mla_prolog_opt

Ascend 950 CATLASS Python implementation of MLA Prolog for the profiled MXFP8 scene (`weight_quant_mode=3`, packed 656-byte KV cache).

The public entry is `src/mla_prolog.py::run`. Pass `weight_layout=1` for the profiled format 29 weights or a contiguous four-dimensional packed carrier. The three weights use ND E8M0 scale tensors. The two input projections use K512 tiles and the query up-projection uses K256 tiles. The query up-projection retains the quantized query in L1 for eligible short-token shapes.

`query_layout=0` returns separate BF16 query-nope and query-rope tensors. `query_layout=1` writes the 576-wide merged output in the MIX launch. The kernel writes the 656-byte cache records at the supplied indices and leaves negative indices untouched.

For the profiled head configurations and up to 512 tokens, the kernel dispatches by token count. DCP uses head-local query projection, absorption and RoPE with row tiles tuned for the input length. Short LTP uses one AIV per Cube. Long LTP uses M256 row tiles and alternating L0B and L0C buffers to overlap absorption with Fixpipe. The public Query and KV cache layouts remain part of the entry contract.

The source SHA-256 is in `solution.json`. The standalone delivery, validation scripts and benchmark results are documented in `MlaProlog_perf_opt/README.md` in the parent project.
