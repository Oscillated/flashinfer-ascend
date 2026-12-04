# CATLASS Python 算子设计

## 设计摘要

- **算子名称：** `mla_prolog`
- **算子类别：** attention 前处理，四段 GEMM 加 RMSNorm、RoPE、MX 量化和 paged cache 写入
- **目标：** 在 Ascend 950 上实现 profiling 中 `MlaPrologV3` 的 MXFP8 路径。DCP 把 query nope 与 rope 分开输出，LTP 在同一次写回里拼成尾轴 576。
- **版本：** `1`
- **目标 DSL 版本：** ascend-catlass 2.3.0
- **执行模式：** local
- **性能要求：** requested
- **状态：** 草稿

执行模式：local

性能要求：requested

DSL 版本：2.3.0。来源是本机已安装的 `ascend-catlass`。PyPI 上没有 2.2.0，当前唯一发行版是 2.3.0，`import catlass._mlir` 已通过。skill 文档里的包名 `ascend-catlass-python` 在本机不存在。

## 执行模式

本机调试，用户已给出 CANN 初始化命令，模式记 `local`。full test 及之后不使用 `deferred`。

## 背景与范围

算子服务 DCP（`T=1..256`，`N=12`）和 LTP（`T=1..96`，`N=96`）。性能硬门禁只卡两个锚点：`dcp-t128-b1` 与 `ltp-t32-b1`。实现使用 CATLASS Python DSL 的 `@tla.kernel` 和 `tla.*`，不设计 C++ 模板接口。

本次只覆盖 profiling 锁定的量化组合：`weight_quant_mode=3`，`kv_cache_quant_mode=3`，`query_quant_mode=0`，`ckvkr_repo_mode=1`，`quant_scale_repo_mode=1`，`tile_size=128`，`cache_mode=PA_BSND`，`query_norm_flag=true`。`quant_scale_ckv`、`smooth_scales_cq`、`actual_seq_len`、`k_nope_clip_alpha` 不进入公开参数。

## 知识依据

知识根目录是工作区旁的符号链接 `.cannbot-knowledge-root`，指向本轮克隆的 cannbot-knowledge。查询词：`mxfp8 gemm`、`gemm optimization ladder`、`multi kernel precision`、`mla prolog`。

采用的条目：

- `knowledge/ops/catlass-dsl/guides/implementation_patterns/gemm_optimization_ladder.md`。已全文阅读。四段 GEMM 的骨架按该阶梯做测前容量预筛，目标第 3 级（L0 双侧双缓冲且 `BK > SK`）。平台容量在 develop 用 `tla.arch.get_capacity_in_bytes` 和 `tla.arch.block_num` 读取，不按型号表写死。
- `knowledge/ops/catlass-dsl/runbooks/runtime/multi_kernel_precision_localization.md` 的通用规则。跨 kernel 边的 dtype、舍入位置和 oracle 写在下文，定位顺序是阶段契约、局部检查、真实链路、双向替换。

`index.md` 的 operator playbooks 没有 MLA Prolog 条目。MX GEMM 的接口以归档样例 `mx_matmul.py` 为准。

## 输入与输出

`He` 为 token 隐藏维，锚点 7168。`Hcq` 为 Q 低秩维，锚点 1536。`D` 为每 head 的 Qc 维，锚点 128。`Dr=64`，`Hckv=512`，block 大小 128，cache 尾轴 656。`query_layout=0` 分开输出，`query_layout=1` 合并输出。`weight_layout=0` 为逻辑 `(K, N)`，`weight_layout=1` 为 FP8 NZ `(N/32, K/16, 16, 32)`。

| 名称 | 方向 | Shape | Dtype | Layout | 含义 |
| --- | --- | --- | --- | --- | --- |
| `token_x` | 输入 | `(T, He)` | FP8 E4M3 | ND | 激活 |
| `weight_dq` | 输入 | `(He, Hcq)` 或 NZ | FP8 E4M3 | ND 或 FRACTAL_NZ | `W_DQ` |
| `weight_uq_qr` | 输入 | `(Hcq, N*(D+Dr))` 或 NZ | FP8 E4M3 | ND 或 FRACTAL_NZ | `[W_UQ \| W_QR]` |
| `weight_uk` | 输入 | `(N, D, Hckv)` | BF16 | ND | 每 head `W_UK` |
| `weight_dkv_kr` | 输入 | `(He, 576)` 或 NZ | FP8 E4M3 | ND 或 FRACTAL_NZ | `[W_DKV \| W_KR]` |
| `gamma_cq` / `gamma_ckv` | 输入 | `(Hcq,)` / `(512,)` | BF16 | ND | RMSNorm gamma |
| `rope_sin` / `rope_cos` | 输入 | `(T, 64)` | BF16 | ND | RoPE 参数 |
| `kv_cache` | 输入输出 | `(Blocks, 128, 1, 656)` | FP8 E4M3 | ND | 打包 cache，按 slot 原地更新 |
| `kr_cache` | 输入输出 | `(0,)` | BF16 | ND | 合并存储下保持为空 |
| `cache_index` | 输入 | `(T,)` | INT64 | ND | 线性 slot，负值跳过写入 |
| `scale_x` | 输入 | `(T, He/32)` | E8M0 | ND | 激活 scale |
| `scale_w_dq` | 输入 | `(Hcq, He/32)` | E8M0 | ND | `W_DQ` scale |
| `scale_w_uq_qr` | 输入 | `(N*(D+Dr), Hcq/32)` | E8M0 | ND | 上投影 scale |
| `scale_w_dkv_kr` | 输入 | `(576, He/32)` | E8M0 | ND | KV 投影 scale |
| `eps_cq` / `eps_ckv` | 输入 | 标量 | FP32 | - | RMSNorm epsilon |
| `qc_qr_scale` / `kc_scale` | 输入 | 标量 | FP32 | - | `α_q` / `α_kv` |
| `query_layout` / `weight_layout` | 输入 | 标量 | INT64 | - | 0/1 开关 |
| `query` | 输出 | `(T, N, 512)` 或 `(T, N, 576)` | BF16 | ND | nope，或 nope‖rope |
| `query_rope` | 输出 | `(T, N, 64)` 或空 | BF16 | ND | 分开布局时的 rope |
| `dequant_scale_q_nope` | 输出 | `(0,)` | FP32 | ND | 本场景不输出 |
| `query_norm` | 输出 | `(T, Hcq)` | FP8 E4M3 | ND | MX 量化后的 `c^Q` |
| `dequant_scale_q_norm` | 输出 | `(T, Hcq/32)` | E8M0 | ND | `query_norm` 的 scale |

`T=0` 时 query、query_rope、query_norm 和 scale 的 token 维为 0，cache 不改。`He`、`Hcq`、`D+Dr` 和 `Hckv` 都必须被 32 整除，NZ 还要求 K 被 16 整除、N 被 32 整除。

## 计算语义

`P(A, W, sA, sW)` 表示 MXFP8 矩阵乘：K 向每 32 个元素一组，用 E8M0 scale 反量化后在 FP32 中累加。E8M0 使用 PyTorch `float8_e8m0fnu` 的解码，偏置 127。

```text
c_q = α_q · RMSNorm(P(token_x, W_DQ))
query_norm, s_q = MxQuant(c_q)
up = P(query_norm, [W_UQ | W_QR], s_q, s_uq)
qc, qr = split(up, D, Dr)
q_n = BF16( BF16(qc) · W_UK )
q_r = BF16(RoPE(qr))

kv, kr = split(P(token_x, [W_DKV | W_KR]), 512, 64)
c_kv = α_kv · RMSNorm(kv)
kv_q, s_kv = PerTileQuant(c_kv)
k_r = BF16(RoPE(kr))
kv_cache[slot] = pack(kv_q, k_r, s_kv) 当 slot >= 0
```

RMSNorm 为 `γ · x / sqrt(mean(x²) + ε)`，在 FP32 中计算。MxQuant 的 scale 为 `2^(floor(log2(group_max)) - 8)`，全零组的 scale 字节为 0，量化值夹到 ±448 后转 FP8。PerTileQuant 的组大小为 128，`scale = max(absmax, 1e-4) / 448`。RoPE 把偶数通道和奇数通道配对，输出按前后半区排列：`lower = even·cos[:32] - odd·sin[:32]`，`upper = even·sin[32:] + odd·cos[32:]`。Cache 行字节为 `[0,512)` FP8 KV、`[512,640)` BF16 KR、`[640,656)` 四个 FP32 scale。

NZ 逆变换是 `(N/32, K/16, 16, 32) -> permute(1,2,0,3) -> (K, N)`。这与 `npu_format_cast(..., 29)` 是否逐字节一致，是待验证假设，develop 首跑用一个小权重对照。

reference、definition、workload 的 SHA-256：

- `reference.py` `40234d3c3bd32f3072575fd33cea36160d5370a34bef8ba3fd0a4acda8e85d69`
- `definition.json` `f7ba9592a9e5c59424b17bc391015f08119fa551f93bb36b869c0f643644676a`
- `workload.jsonl` `6a4af645ff09594e2f074787ce498924f71fe93d0b6ed00ac5f023842edebdd4`

### Reference Validation

L2 命令在真实 NPU 上按 4 片执行，每片一个 `--output`，片内每个 case 60 秒。证据写入 `evidence/reference-cases-*.json`。

```bash
source /home/chenlyucheng/community_pkg/CANN930/Ascend_1113/cann/set_env.sh
/home/chenlyucheng/miniconda3/envs/py311/bin/python tools/validate_reference.py \
  --workload workload.jsonl --device npu:0 --offset <off> --limit <lim> \
  --output evidence/reference-cases-<shard>.json
```

## 实现方案

### 算法

自然划分成三个 `@tla.kernel`，host 侧按依赖顺序 launch。每个 kernel 只读形式参数和 `tla.*`。

- `K_cq`：MM1 与 RMSNorm、MxQuant。写出 `query_norm`、`dequant_scale_q_norm`。
- `K_kv`：MM2 与 RMSNorm、PerTileQuant、RoPE、scatter。更新 `kv_cache`。它和 `K_cq` 只共享 `token_x`，没有数据依赖。
- `K_q`：MM3、按 head 拆分、RoPE，再做 MM4。写出 `query` 与 `query_rope`。它消费 `K_cq` 的量化结果。

MM1、MM2、MM3 用 `tla.mmad_mx`，scale 走样例 `mx_matmul.py` 的 GM layout tag，由 DMA 做 fractal，host 不预打包 scale。MM4 是 BF16 `tla.mmad`。RoPE、RMSNorm 和量化在 vector 侧完成。

### 融合范围与性能依据

用户批准的方案要求按单 kernel 交付，因为锚点时延预算是 35–43 微秒。`fusion.mode=single_kernel`。

- structural_verdict: multi
- merge_required: true

自然划分是三个 kernel。design 不把它们改写成一个 kernel。develop 先交多 kernel 版，通过 full test #1 后再 merge。

| 阶段 | 交付 | 验收 |
| --- | --- | --- |
| 第一阶段 develop | 三个 kernel | full test #1 |
| 第二阶段 merge | 一个 kernel | focused test 与 full test #2 |

| 段 | 原 kernel | 计算范围 | 输出（GM/片上） |
| --- | --- | --- | --- |
| MM1+norm | `K_cq` | `T×7168×1536` MXFP8 加 RMSNorm、MxQuant | `query_norm` 落 GM；供 MM3 的量化 `c^Q` 先落 GM |
| MM2+cache | `K_kv` | `T×7168×576` MXFP8 加量化、RoPE、scatter | cache 行落 GM |
| MM3+MM4 | `K_q` | MXFP8 上投影，再 BF16 `W_UK` | query 落 GM |

| 边界 | 发布方 → 等待方 | 前后段映射是否一致 | 覆盖核范围 | 原语 |
| --- | --- | --- | --- | --- |
| MM1 与 MM2 | 无依赖，写不同 GM | 各自按输出 tile 领任务 | 全部 AIC | 不设栅栏，同一 cube 程序里先做完 MM1 再做 MM2 |
| GEMM → RMSNorm / cache | cube → vector | 不一致。cube 按输出 tile，vector 按 token 行 | 全部 AIC/AIV | `tla.sync_all()` |
| `c^Q` | vector → MM3 cube | 不一致。vector 按行，MM3 按 N 向分核 | 全部 AIC/AIV | `tla.sync_all()` |
| MM3 → Qc / RoPE | cube → vector | 不一致 | 全部 AIC/AIV | `tla.sync_all()` |
| Qc | vector → MM4 cube | 不一致。Qc 以 `(heads, T, D)` 落 GM | 全部 AIC/AIV | `tla.sync_all()` |
| MM4 → query 布局 | cube → vector | 不一致 | 全部 AIC/AIV | `tla.sync_all()` |
| cache | 无下游 | 不适用 | 写出的 slot | 不设栅栏 |

`tla.sync_all()` 是知识库里「跨引擎且映射不一致」的全局栅栏，对应 `SyncAll<false>()` 的组合语义。栅栏写在每段 tile 循环外面，空核也到达。MM1 与 MM2 不合成宽 GEMM，配对计时后再决定要不要合成。Qc 以 BF16 落 GM，不占用第二份 L0C。

### 数据流

1. `K_cq` 读 `token_x`、`W_DQ` 和两侧 scale，FP32 累加，RMSNorm 后做 MxQuant，写出 query_norm。
2. `K_kv` 读同一份 `token_x` 和 `W_DKV|W_KR`，前 512 列 RMSNorm 后 per-tile 量化，后 64 列 RoPE，按 `cache_index` 写入 656 字节。
3. `K_q` 用 query_norm 做 MM3，得到 `(T, N, D+Dr)`。Qc 先舍入到 BF16 再做 MM4。Qr 做 RoPE。`query_layout=1` 时把 nope 和 rope 拼在尾轴写出，rope 输出为空。

### Tiling 与 Layout

MM1 骨架在本机 Ascend950DT 上选定 `BM=128, BN=128, BK=128, SK=32, sm=2, sn=12`。设备读到的容量是 L1 512 KiB、L0A/L0B 各 64 KiB、L0C 256 KiB、32 个 AIC。`BM=BN=256` 只能切出 6 个输出块，26 个核空闲。改成 128 后是 24 个输出块，精度 `allclose` 通过，`mac_ratio=0.842`，`mte2_ratio=0.930`，`mac+mte2=1.772`。相对 `torch.mm` 的事件时间比是 2.43，过不了 1.08 的默认线，原因写在 `ITERATIONS.md` 的 skeleton 豁免里。骨架驱动器只接受 bf16/fp16/fp32，所以这条流水是同一 M/N/K 的 bf16，不是 MXFP8。

DCP 的 MM1 是 `M=128, N=1536, K=7168`，M 小于核数，只切 M 会留下空核。LTP 的 MM3 是 `M=32, N=18432, K=1536`，A 矩阵约 32×1536 字节量级，优先让 A 常驻、N 向分核。这两个形状不共用一套 tile。

搬运量用强制流量估算，重读次数在骨架实测前按 1 计。DCP 锚点约 23.9 MB，LTP 锚点约 61.3 MB。有效 MTE2 带宽要在 develop 用 `mte2_ratio ≥ 0.95` 的探针标定，本阶段不把 HBM 峰值当地面带宽。若切 N 导致每个核重读 A，搬运量按核上的 A 重读次数相乘，这是相对 `basic_matmul` 行切分的主要差异。

### GEMM 骨架与优化阶梯（含 MMAD 时必填）

- 是否含 MMAD：是
- 包含的 matmul 阶段：MM1 / MM2 / MM3 / MM4
- 知识条目：`knowledge/ops/catlass-dsl/guides/implementation_patterns/gemm_optimization_ladder.md`，已全文阅读
- 目标级别：第 3 级。四段都按 L1 双缓冲加 L0 双侧双缓冲设计。第 2 级只作为预筛淘汰后的回退，不作为目标。
- 骨架验证 shape：主 matmul MM1 为 `M=256, N=1536, K=7168, dtype=fp8, batch=1`
- 来源 dev 用例：`dcp-t256-b1`
- 全部 matmul 阶段清单（逐行）：`MM1 / K_cq / 35% / (256,1536,7168,fp8,1) / dcp-t256-b1；MM2 / K_kv / 15% / (256,576,7168,fp8,1) / dcp-t256-b1；MM3 / K_q / 35% / (96,18432,1536,fp8,1) / ltp-t96-b1；MM4 / K_q / 15% / (96,512,128,bf16,96) / ltp-t96-b1`
- 骨架形态：每段剥掉 RMSNorm、RoPE、量化和 scatter，只留单 GEMM。骨架不改变上面的三 kernel 划分。融合后的有效算力在 epilogue 叠上之后再测，相对骨架掉过 15% 要写明原因。
- 首版骨架必须包含：L1A/L1B 各 2 份、L0A/L0B 各 2 份、`BK > SK`、每份片上缓冲一块 `tla.mutex`。同步只用 mutex。L0C 单列。
- 明确排除的反模式：单缓冲串行、`BK == SK`、多个缓冲共享同一 mutex。
- skeleton 性能验收：按 `catlass-python-develop` 的 skeleton 性能 DoD。不达标且有带宽、尾块或波次证据时记 `passed (waived)`。

### 结构类型与参考样例

- 整体结构：三个 kernel。`K_cq` 与 `K_kv` 是 Cube 后接 Vector。`K_q` 是 Cube、Vector、Cube。任务按输出 tile 分到核上，kernel 之间用 GM 张量交接。
- 结构类型：组合。单段最接近 Cube-Vector 与 Cube-Vector-Cube，整算子没有一个四段样例。
- 主参考样例（整体结构，可为空）：`examples/python/tla_dsl/experimental/kernel/matmul/matmul_add_chain/matmul_add_chain.py`
- 整体结构匹配点 / 偏离点：匹配点是两段 MMAD 中间夹一段 vector，累加在片上 FP32。偏离点是本算子还有独立的 MM1/MM2，中间 vector 是拆分和 RoPE 而不是加 bias，并且 MM3 是 MXFP8、MM4 是 BF16。
- 参考样例可运行性（逐个样例登记）：`matmul_add_chain/matmul_add_chain.py` → passed。`M=N=K=64` 的 BF16 输入，`run()` 返回 `(64, 64)`，退出码 0，日志 `evidence/reference/matmul_add_chain.log`。需要把 CANN 的 `python/site-packages` 放进 `PYTHONPATH`，否则 `import acl` 失败。局部参考 `tla/kernel/matmul/mx_mmad/mx_matmul.py`、`experimental/kernel/matmul/matmul_exp_scale_ub/matmul_exp_scale_ub.py`、`experimental/kernel/vec/rmsnorm`、`experimental/kernel/vec/rope_kv_cache`、`experimental/kernel/vec/dynamic_quant` → not_run。它们的机制会在对应 kernel 里复用，复用前各实跑一次，未复用前不把它们的 flag 写法抄进设计。
- 任务映射与结论迁移：`matmul_add_chain` 把输出 tile 分给各核。`K_q` 可以沿用「一个核负责一块输出」的映射。MM3 的 N 远大于 M，核的划分轴改到 N，并发度约等于核数而不是 `ceil(T/BM)`。`token_x` 被 MM1 和 MM2 各读一次时，强制流量要加一份激活；合成宽 GEMM 后这份重读消失。这些数在骨架阶段用实测流量替换。
- 局部参考样例（补机制或组合）：`mx_matmul.py` 补 `mmad_mx` 和 E8M0 layout tag；`matmul_exp_scale_ub.py` 补 Cube 结果进 vector；`rmsnorm`、`rope_kv_cache`、`dynamic_quant` 补三段 vector。
- 组合后的整体结构（无主参考时必填）：顺序是 `K_cq` 与 `K_kv` 并行于数据依赖之外，然后 `K_q`。接口是 GM 上的 `query_norm` 加 scale。验证方式是每条跨 kernel 边都有 reference 中间量。
- 不适用点：样例没有 656 字节打包，也没有负索引跳过。这部分按 reference 的字节布局另写，不从样例推断。

重跑主参考的命令，安装完成后执行：

```bash
source /home/chenlyucheng/community_pkg/CANN930/Ascend_1113/cann/set_env.sh
cd .catlass-python/references/catlass/python/tla_dsl
timeout 600s /home/chenlyucheng/miniconda3/envs/py311/bin/python -m pip install -e .
cd ../../examples/python/tla_dsl/experimental/kernel/matmul/matmul_add_chain
timeout -k 5 60s /home/chenlyucheng/miniconda3/envs/py311/bin/python -c 'import torch; from matmul_add_chain import run; z=torch.randn(64,64,device="npu"); print(run(z,z,z,z,z).shape)'
```

### 数值契约（所有算子必填）

| 阶段 / 中间量 | 存储 dtype | 累加 dtype | 窄化或提升发生在哪一步 | 舍入 / 饱和 / 近似 |
| --- | --- | --- | --- | --- |
| MM1 / MM2 / MM3 累加器 | FP32 | FP32 | 输入 FP8 先按 E8M0 放大到 FP32 | 组内一次反量化，K 向只在 FP32 累加 |
| `c_q` / `c_kv` | FP32 | FP32 | RMSNorm 全程 FP32 | `rsqrt` 使用 PyTorch FP32 |
| `query_norm` | FP8 E4M3 | FP32 | MxQuant 时夹到 ±448 再转 FP8 | scale 为 2 的幂，再编码 E8M0 |
| MM3 的 A | FP8 + E8M0 | FP32 | 使用刚写出的 query_norm，不再用 RMSNorm 的 FP32 | 这是本算子的定义，MM3 不读未量化的 `c_q` |
| Qc | BF16 | FP32 | MM3 的 FP32 结果在进 MM4 前转 BF16 | 一次舍入 |
| MM4 | BF16 输出 | FP32 | 输出转 BF16 | 一次舍入 |
| Qr / Kr | BF16 | FP32 | RoPE 在 FP32，写出时转 BF16 | 一次舍入 |
| KV tile | FP8 | FP32 | `max(abs,1e-4)/448` 后夹到 ±448 | 四个 FP32 scale 进 cache |
| cache 行 | FP8 视图 | - | KR 以 BF16 字节放入 512 之后 | 不二次量化 KR |

标杆步骤映射：

| reference 步骤 | 对应 kernel 阶段 | 存储 / 累加 dtype | 舍入与顺序 | 对齐结论 |
| --- | --- | --- | --- | --- |
| `_mx_gemm` of `W_DQ` | `K_cq` MM1 | FP32 / FP32 | K 组先反量化再乘，FP32 累加 | 一致 |
| `_rmsnorm` × `α_q` | `K_cq` vector | FP32 / FP32 | gamma 先转 FP32 | 一致 |
| `_mx_quant` | `K_cq` vector | FP8 / FP32 | 夹紧后一次转 FP8 | 一致 |
| `_mx_gemm` of `W_UQ_QR` | `K_q` MM3 | FP32 / FP32 | A 使用量化后的 query_norm | 一致 |
| reshape 与 `to(bf16)` of Qc | `K_q` vector | BF16 / FP32 | 进 MM4 前一次舍入 | 一致 |
| `_rope_interleave_half` of Qr | `K_q` vector | BF16 / FP32 | FP32 旋转后一次转 BF16 | 一致 |
| `einsum` `W_UK` | `K_q` MM4 | BF16 / FP32 | BF16 输入、FP32 累加、BF16 输出 | 一致 |
| `_mx_gemm` of `W_DKV_KR` | `K_kv` MM2 | FP32 / FP32 | 与 MM1 相同的 MX 规则 | 一致 |
| `_rmsnorm` × `α_kv` | `K_kv` vector | FP32 / FP32 | 只作用于前 512 列 | 一致 |
| `_per_tile_quant` | `K_kv` vector | FP8 / FP32 | 1e-4 下限，除以 448 | 一致 |
| `_rope_interleave_half` of Kr | `K_kv` vector | BF16 / FP32 | 与 Qr 同一公式 | 一致 |
| `_pack_cache_rows` 与 scatter | `K_kv` vector | 字节打包 | 负索引不写 | 一致 |
| `torch.cat` when layout is 1 | `K_q` epilogue | BF16 / - | 尾轴拼接，不另做舍入 | 一致 |

- reference 精度路径：FP8 和 BF16 都先转 FP32 再计算，结果按上表的输出 dtype 转回。
- 累加 / 归约顺序：每个 GEMM 的全部 K 在一次矩阵乘里累加，reference 不按 K 分段落盘。实现同样要求单个输出 tile 的 K 在同一次 launch 内于片上 FP32 累加完。
- 舍入 / 饱和 / 近似：FP8 转换使用 PyTorch 默认舍入并先夹到 ±448。目标包没有可导入的 DSL cast API，RINT 是否与 PyTorch 默认一致留到 develop 的机制探针，不假设包里一定有名为 RINT 的开关。
- 无效值与边界语义：`T=0` 不写 cache。负 `cache_index` 跳过该 token 的 cache 写入，Q 和 query_norm 仍计算。索引在用例里互异。NaN 和 Inf 视为失败。
- 容差口径：BF16 输出 `max_atol=0.7`、`max_rtol=0.05`、`required_matched_ratio=0.99`、`max_error_cap=1024`。FP8 cache 与 query_norm 在反量化到 FP32 后使用 `max_atol=1`、`max_rtol=0.05`、`required_matched_ratio=0.99`、`max_error_cap=32`。E8M0 scale 先解码成 FP32，`max_atol=1e-5`、`max_rtol=1e-5`、`required_matched_ratio=1`、`max_error_cap=1e-4`。`max_error_cap` 是绝对误差硬上限，必须盖住存储格式的一个码距：BF16 在 `|x|∈[32768, 65536)` 的单位是 256，`dcp-t64-b64` 的 KR 为 `-62720` 对 `-62464`，绝对差 256、恰好 1 个单位；两倍单位到 65536 这一档是 1024。FP8 E4M3 在 `[256, 448]` 的码距是 32，`ltp-t96-b1` 的 query_norm 为 144 对 128，是 `[128, 256)` 档的一个码距 16。atol、rtol 和匹配比例没有放宽。硬件 `mmad_mx` 按 128 的 K 块在片上 FP32 累加，reference 是先反量化再做一次 `matmul`，两者在舍入前可以差到让存储值落到相邻码点。
- 分段 matmul 判定：reference 没有把 K 切成多段再在 GM 上累加。判定成立，四段都按完整 matmul 实现。中间量主要是 `query_norm`，锚点约 `T×1536` 字节，远小于设备 HBM。不需要 split-K。
- 与标杆的对齐结论：reference 自己就是标杆。相对教材公式，MM3 的左矩阵是量化后的 `c^Q` 而不是 RMSNorm 的 FP32 原值。这是 profiling 输出 `query_norm` 并且上投影权重为 MXFP8 时的定义，不算实现偏差。NZ 字节序若与 `npu_format_cast` 不同，记为 develop 要补的 deviation，当前用例默认 `weight_layout=0`，只有 `gen-nz` 走 NZ。

### 跨 kernel 阶段 oracle（多 kernel 时必填）

- 跨 kernel 边：`K_cq` → `K_q`，中间量是 `query_norm` 与 `dequant_scale_q_norm`。`K_kv` 没有下游 kernel。
- 数学语义：量化后的 `c^Q`，供 MM3 反量化。
- shape/stride/有效区/padding：`(T, Hcq)` 与 `(T, Hcq/32)`，连续 ND，无 padding。
- 输入/输出 dtype、累加 dtype、舍入位置：FP32 RMSNorm 结果量化为 FP8，累加仍在 MM3 的 FP32。舍入只发生在 MxQuant。
- 归约/重复 ID/chunk 顺序：按 token 行独立，组内 32 个元素一个 scale。
- 消费分支：只被 MM3 消费，同时作为公开输出。
- 对应 oracle：`reference.py` 的 `_mx_quant` 返回值。
- 阶段检查计划：局部检查用 reference 的 query_norm 喂一个只含 MM3 的探针；真实链路比较候选 query_norm 与 reference；双向替换在精度失败时做，替换时保持 FP8 与 E8M0，不改成 FP32 直通。

### 内存与同步

多 kernel 版的 kernel 之间只通过 GM 交接，不在 design 里选择 cross flag。kernel 内部骨架用 mutex。cache 写入只覆盖 `cache_index` 中非负且互异的 slot。workspace 至少要放下 `query_norm` 和 MM3 的 Qc 缓冲；具体字节在 develop 按 `T` 的最大值 256、`N` 的最大值 128 估算，并对照设备可用 HBM。

## 正确性验证

`workload.jsonl` 有 38 条，`workload_dev.jsonl` 有 31 条。用户用例 16 条，全部进入 dev 子集。`focused_cases` 是 `dcp-t128-b1`、`ltp-t32-b1`、`gen-t0`、`gen-negative`、`gen-t7`。

L2 reference 执行 device：`npu:0`。

| 用例 | 类别 | 输入摘要 | 预期结果 |
| --- | --- | --- | --- |
| `dcp-t128-b1` | 锚点 | `T=128,N=12`，cache 5388 块，分开输出 | 与 reference 的 BF16 query 和 656 字节 cache 一致 |
| `ltp-t32-b1` | 锚点 | `T=32,N=96`，cache 11136 块，合并输出 | query 为 `(32,96,576)`，query_rope 为空 |
| `gen-t0` | 边界 | `T=0` | 空 query，cache 不变 |
| `gen-negative` | 边界 | 首个索引为 -1 | 未写中的 cache 行与输入相同 |
| `gen-nz` | 布局 | 4 维 NZ 权重 | 与逻辑 `(K, N)` 同一数值 |

全量测试命令在 candidate 存在后执行，分 4 片：

```bash
source /home/chenlyucheng/community_pkg/CANN930/Ascend_1113/cann/set_env.sh
/home/chenlyucheng/miniconda3/envs/py311/bin/python tools/bench_local.py \
  --solution solution.json --definition definition.json --workload workload.jsonl \
  --device npu:0 --offset <off> --limit <lim> --output evidence/fulltest-<shard>.json \
  --seed 0 --warmup 1 --trials 1 --case-timeout 60
```

### Dev Workload 子集

`workload_dev.jsonl` 共 31 条。`origin=user` 为 DCP 的 `T∈{1,32,64,128,256}`、`B∈{1,64}` 以及 LTP 的 `T∈{1,32,96}`、`B∈{1,24}`。`origin=agent_supplemented` 为 `gen-t7`、`gen-t127`、`gen-n1`、`gen-n128`、`gen-he1024`、`gen-hcq2048`、`gen-d192`、`gen-alpha0`、`gen-alpha-half`、`gen-eps`、`gen-t0`、`gen-negative`、`gen-merge-switch`、`gen-split-switch`、`gen-nz`。全部 optimize 轮次共用这份子集。

## 性能目标

性能要求：requested。Benchmark 使用 `workload.jsonl`，锚点门禁只看 `dcp-t128-b1` 与 `ltp-t32-b1`。计时用 `torch.npu.Event` 包住 `run`，预热 10 次、测量 20 次，报 median。编译和格式转换不计入。结果写入 `evidence/bench/result.json`，指标路径是 `performance.candidate.mean_ms`，并另记每个锚点的 `mbu` 与 `mfu`。

```bash
source /home/chenlyucheng/community_pkg/CANN930/Ascend_1113/cann/set_env.sh
/home/chenlyucheng/miniconda3/envs/py311/bin/python tools/bench_local.py \
  --solution solution.json --definition definition.json --workload workload.jsonl \
  --device npu:0 --output evidence/bench/result.json \
  --seed 0 --warmup 10 --trials 20 --case-timeout 60
```

Profiling 用 `torch_npu.profiler` 的 Level1 与 `AiCMetrics.PipeUtilization`，文本导出到 `evidence/profile/`。`anti_hack.status` 先记 `disabled`，单 kernel 交付后改为检查每次 launch 一个 kernel。

门槛来自用户原话和已批准方案：两个锚点 `max(MBU, MFU) ≥ 0.8`，并且 device median 小于同机同口径的 CANN `MlaPrologV3` 与 cannbot-dsl `quant_mla_prolog`。方向是时延更低、利用率更高。迭代上限 30 轮。最小提升比例 0.01。停滞阈值是连续 3 轮相对提升低于 0.01，并且当轮 profiling 的第一瓶颈已经作为改动轴尝试过。`skeleton_ratio ≥ 0.80` 不能在门槛未达到时结束优化。LTP 35 微秒是次级目标，不写入模式 A 的失败条件；若强制流量屋顶已经高于 35 微秒，在结果里写明屋顶时间。

MBU 与 MFU 的分子用强制字节和强制 FLOPs，分母用同机实测的峰值带宽和峰值算力。峰值在 benchmark 前用大块拷贝和大 MXFP8 GEMM 标定。

## 修改范围

- `examples/python/tla_dsl/experimental/kernel/attention/mla_prolog/`：本工作区，包含 kernel、reference、workload 和 evidence。
- `Code/Projects/AR/MlaProlog_perf_opt/`：竞品脚本、性能结果和说明。不改算子数学定义。

Solution 路径：`solution.json`，由 develop 生成。

## 风险与评审重点

`risk_level: high`。

- DSL 包当前不可导入，主参考没有实跑。review 要核对 develop 是否先补上实跑再写 skeleton。
- NZ 物理布局、RoPE 半区顺序和 E8M0 全零组要与 CANN 首跑对照。
- MM3 使用量化后的 `c^Q`。若候选改用 FP32 `c^Q` 直通，数学语义就和 reference 不同。
- 三个 kernel 的任务轴不一致，merge 可能要缩 tile。缩 tile 后要重测时延，回退超过 5% 不能交付多 kernel 版。
- 目标评审重点：跨 kernel 的 query_norm 契约、cache 656 字节顺序、DCP/LTP 两种 query 布局、四段 GEMM 是否都有独立骨架记录。

## 交付与证据

- 证据目录：`evidence/`
- 交付形式：工作树修改
- 知识收录：完成时再写入 `.catlass-python/knowledge/learned/`

## 设计状态

- **状态：** 已确认（默认直通，无需用户批准）
- **确认时间：** `2026-12-02T16:55:00+08:00`

## 上板续轮

续轮实现从同一 MIX kernel 的 GM 输出路径入手。MM1 和 MM2 的 tile 领用起点错开。KV epilogue 在 MM3 窗口运行。短 token 的 MM3 从 L1 复用同核 Q 与 E8M0 scale。MM4 使用 Query 输出的行跨度直接写 nope，AIV 把 RoPE 写入同一个输出的尾列或独立张量。当前实现支持 ND、真实 format 29 及四维预打包 NZ，通用场景保留已冻结的 38 条精度用例。

`run` 在固定地址重复调用中复用已绑定输出。参数或输入 Tensor 变化时为 Query 和 query_norm 分配独立结果。前后请求的 KV cache 按接口约定共享点名的输入缓存。全量检查在候选原地更新前运行 reference，并逐字节检查未触及的槽位。

详细结构差距、实测利用率和两家竞品的量化舍入差异见 [开发方案](../../../../../mla_prolog_catlass_python_开发方案.md) 与 [性能报告](../../../../../results/continuation/README.md)。
