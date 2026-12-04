# mla_prolog_opt

Ascend 950 CATLASS Python implementation of MLA Prolog for the profiled MXFP8 scene (`weight_quant_mode=3`, packed 656-byte KV cache).

The public entry is `src/mla_prolog.py::run`. Pass `weight_layout=1` for the profiled format 29 weights or a contiguous four-dimensional packed carrier. The three MXFP8 weights use ND E8M0 scale tensors.

`query_layout=0` returns separate BF16 query-nope and query-rope tensors. `query_layout=1` writes the 576-wide merged output in the MIX launch. The kernel writes the 656-byte cache records at the supplied indices and leaves negative indices untouched.

## Kernel implementation

1. **Input projection.** Cube projects the MXFP8 input into the Cq and the packed Ckv/Kr streams. It schedules both projections across the grid and uses Split-K for eligible shapes. AIV merges the FP32 partial sums during normalization. L1 staging and L0 MMA tiles are selected separately, so a larger GM transfer can feed multiple MMA steps.
2. **Query normalization and up-projection.** AIV applies RMSNorm to Cq and quantizes groups of 32 channels to E4M3 with E8M0 scales. Cube projects the normalized query to Qc/Qr. Eligible short-token shapes reuse the quantized query in L1 across heads. In the single M256 LTP block, each Cube uses the unused halves of its two L1 activation and scale buffers to retain the first two K256 panels for its next two heads.
3. **Query output.** Cube holds each BF16 Qc head in L1 for absorption with `weight_uk`. Head-level events let AIV rotate Qr while Cube continues absorption. DCP uses row tiles from M16 through M128. LTP uses one AIV per Cube for short sequences and M256 row tiles for long sequences. The long LTP path alternates two L0B/L0C slots over four N128 panels so absorption can overlap Fixpipe output.
4. **Cache output.** AIV normalizes Ckv, quantizes it in 128-channel tiles, applies RoPE to Kr, and scatters 656-byte records in place. Each record contains 512 bytes of FP8 Ckv, 128 bytes of BF16 Kr and 16 bytes of FP32 scales.

## Full performance matrix

Measurements use Ascend 950DT, CANN 9.3 `MlaPrologV3`, cannbot-dsl 0.8.4 `quant_mla_prolog`, and CATLASS DSL 2.3.0. The 40 cases include 16 original scene cases and 24 generalization cases. Each scene covers token counts up to 512 and batch sizes up to 64. T counts total token rows and B counts requests used to map paged cache indices.

Each row comes from a fresh three-way run with the same inputs, physical card and native NZ MXFP8 weights. Latency is the median of eight layout-aligned device samples. It includes the cannbot-dsl split for DCP or the CANN merge for LTP as needed. MBU divides compulsory bytes by the measured bandwidth roof and the device latency. MFU divides the sum of MXFP8 and BF16 work expressed in time at their respective measured roofs by the device latency. Each row uses the same card-specific roofs and logical work for all three implementations.

CATLASS passed all 40 cases against the Torch reference, the original 38-case precision suite, five real-NZ layout checks and two additional M256 tail cases. The two native competitors differ from the project oracle on Query and Qnorm in this workload. Their times, MFU and MBU are reported as measured for the built-in implementations.

### DCP

| T | B | Suite | CATLASS µs | CATLASS MFU | CATLASS MBU | CANN µs | CANN MFU | CANN MBU | cannbot-dsl µs | cannbot-dsl MFU | cannbot-dsl MBU |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | Original | 16.556 | 0.28% | 38.78% | 17.376 | 0.27% | 36.95% | 25.851 | 0.18% | 24.83% |
| 1 | 64 | Original | 17.078 | 0.28% | 37.61% | 17.863 | 0.26% | 35.95% | 25.657 | 0.18% | 25.03% |
| 7 | 8 | Generalization | 17.358 | 1.90% | 37.25% | 18.482 | 1.78% | 34.99% | 27.196 | 1.21% | 23.78% |
| 32 | 1 | Original | 19.294 | 7.82% | 34.46% | 21.114 | 7.15% | 31.49% | 29.462 | 5.12% | 22.57% |
| 32 | 64 | Original | 19.444 | 7.76% | 34.12% | 21.276 | 7.09% | 31.18% | 28.770 | 5.25% | 23.06% |
| 64 | 1 | Original | 23.840 | 12.66% | 28.83% | 25.488 | 11.84% | 26.96% | 36.437 | 8.28% | 18.86% |
| 64 | 8 | Generalization | 23.472 | 12.86% | 29.32% | 25.945 | 11.64% | 26.52% | 35.380 | 8.53% | 19.45% |
| 64 | 64 | Original | 24.111 | 12.51% | 28.53% | 25.410 | 11.87% | 27.08% | 36.370 | 8.30% | 18.92% |
| 128 | 1 | Original | 30.023 | 20.08% | 24.48% | 36.020 | 16.74% | 20.40% | 39.863 | 15.13% | 18.44% |
| 128 | 16 | Generalization | 30.776 | 19.62% | 23.83% | 36.141 | 16.70% | 20.29% | 39.561 | 15.26% | 18.54% |
| 128 | 64 | Original | 30.166 | 20.02% | 24.36% | 35.846 | 16.84% | 20.50% | 39.683 | 15.22% | 18.52% |
| 129 | 7 | Generalization | 35.249 | 17.26% | 20.84% | 47.196 | 12.89% | 15.56% | 45.877 | 13.26% | 16.01% |
| 256 | 1 | Original | 43.523 | 27.74% | 18.99% | 65.903 | 18.32% | 12.54% | 48.047 | 25.13% | 17.21% |
| 256 | 32 | Generalization | 44.129 | 27.35% | 18.77% | 65.707 | 18.37% | 12.60% | 48.447 | 24.91% | 17.09% |
| 256 | 64 | Original | 44.094 | 27.38% | 18.76% | 65.317 | 18.48% | 12.66% | 48.316 | 24.99% | 17.12% |
| 511 | 63 | Generalization | 73.642 | 32.69% | 13.78% | 125.535 | 19.18% | 8.08% | 75.218 | 32.00% | 13.49% |
| 512 | 1 | Generalization | 73.644 | 32.80% | 13.79% | 125.203 | 19.29% | 8.11% | 75.272 | 32.09% | 13.49% |
| 512 | 64 | Generalization | 73.786 | 32.73% | 13.73% | 125.939 | 19.18% | 8.04% | 75.410 | 32.02% | 13.44% |

### LTP

| T | B | Suite | CATLASS µs | CATLASS MFU | CATLASS MBU | CANN µs | CANN MFU | CANN MBU | cannbot-dsl µs | cannbot-dsl MFU | cannbot-dsl MBU |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | Original | 26.469 | 0.49% | 66.87% | 27.698 | 0.47% | 63.90% | 31.036 | 0.42% | 57.03% |
| 1 | 24 | Original | 26.095 | 0.50% | 67.85% | 27.989 | 0.47% | 63.26% | 30.431 | 0.43% | 58.18% |
| 1 | 64 | Generalization | 25.395 | 0.51% | 69.62% | 27.752 | 0.47% | 63.70% | 30.813 | 0.42% | 57.38% |
| 32 | 1 | Original | 28.332 | 14.73% | 66.55% | 34.572 | 12.07% | 54.54% | 33.717 | 12.38% | 55.92% |
| 32 | 8 | Generalization | 29.289 | 14.25% | 64.35% | 33.756 | 12.36% | 55.84% | 33.882 | 12.31% | 55.63% |
| 32 | 24 | Original | 29.102 | 14.34% | 64.65% | 34.219 | 12.20% | 54.98% | 33.689 | 12.39% | 55.85% |
| 32 | 64 | Generalization | 28.624 | 14.57% | 65.87% | 33.782 | 12.34% | 55.82% | 33.837 | 12.32% | 55.73% |
| 33 | 7 | Generalization | 31.785 | 13.54% | 59.44% | 36.162 | 11.90% | 52.24% | 36.658 | 11.74% | 51.53% |
| 64 | 1 | Generalization | 36.184 | 23.07% | 55.27% | 41.975 | 19.89% | 47.65% | 40.849 | 20.44% | 48.96% |
| 64 | 16 | Generalization | 36.472 | 22.88% | 54.87% | 42.379 | 19.69% | 47.22% | 38.526 | 21.66% | 51.95% |
| 64 | 64 | Generalization | 36.310 | 22.98% | 55.18% | 42.222 | 19.76% | 47.45% | 38.388 | 21.74% | 52.19% |
| 96 | 1 | Original | 44.969 | 27.84% | 47.14% | 57.951 | 21.60% | 36.58% | 49.931 | 25.07% | 42.45% |
| 96 | 24 | Original | 44.727 | 27.98% | 47.45% | 54.401 | 23.01% | 39.01% | 48.667 | 25.72% | 43.61% |
| 96 | 64 | Generalization | 44.687 | 28.02% | 47.44% | 54.088 | 23.15% | 39.19% | 50.014 | 25.03% | 42.38% |
| 127 | 24 | Generalization | 49.886 | 33.17% | 44.86% | 64.984 | 25.47% | 34.44% | 52.246 | 31.67% | 42.83% |
| 128 | 1 | Generalization | 50.388 | 33.14% | 44.49% | 63.578 | 26.26% | 35.26% | 52.610 | 31.74% | 42.61% |
| 128 | 32 | Generalization | 50.061 | 33.35% | 44.68% | 64.895 | 25.73% | 34.47% | 51.593 | 32.36% | 43.36% |
| 128 | 64 | Generalization | 49.892 | 33.46% | 44.86% | 63.127 | 26.44% | 35.46% | 54.739 | 30.49% | 40.89% |
| 256 | 16 | Generalization | 73.340 | 45.51% | 37.03% | 120.213 | 27.77% | 22.59% | 74.638 | 44.72% | 36.38% |
| 511 | 63 | Generalization | 140.525 | 47.38% | 26.06% | 242.577 | 27.45% | 15.10% | 146.248 | 45.53% | 25.04% |
| 512 | 1 | Generalization | 140.671 | 47.48% | 26.06% | 244.803 | 27.28% | 14.97% | 146.684 | 45.54% | 24.99% |
| 512 | 64 | Generalization | 140.738 | 47.45% | 25.99% | 240.659 | 27.75% | 15.20% | 146.003 | 45.74% | 25.05% |

CATLASS led both competitors on all 18 DCP and 22 LTP layout-aligned medians. For LTP T256/B16, the matrix measured CATLASS at 73.340 µs, CANN at 120.213 µs and cannbot-dsl at 74.638 µs. Two independent repeats on cards 3 and 5 retained a 0.922 µs and 1.739 µs lead over cannbot-dsl, respectively.

CATLASS led both competitors on 24/40 raw kernel medians and 9/40 synchronized end-to-end medians. Peak CATLASS MBU/MFU over the matrix was 38.8%/32.8% for DCP and 69.6%/47.5% for LTP. The 80% utilization goal remains open.

## Reproduction

The packaged source digest is recorded in [`solution.json`](solution.json). The benchmark scripts, frozen workload, raw measurements and precision results are in the parent project's `MlaProlog_perf_opt` directory. See `results/generalization-950/followup/README.md` there for the experiment log, exact-source verification and matrix commands.
