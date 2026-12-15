# mla_prolog_opt

面向 Ascend 950 的 CATLASS Python MLA Prolog 算子。入口为 [`src/mla_prolog.py` 中的 `run`](src/mla_prolog.py)，支持动态 token 数、分开或合并输出 Query，以及原地更新分页 KV 缓存。

[产品支持情况](#产品支持情况) · [功能说明](#功能说明) · [参数说明](#参数说明) · [约束说明](#约束说明) · [调用说明](#调用说明) · [实现方案](#实现方案) · [动态版本验证](#动态版本验证) · [变长调用开销](#变长调用开销) · [全量性能表](#动态版本实测性能) · [性能测试流程](#性能测试流程)

## 产品支持情况

|产品      | 是否支持 |
|:----------------------------|:-----------:|
|<term>Ascend 950PR&950DT系列产品</term>|      √     |
|<term>Atlas A3系列产品</term>|      ×     |
|<term>Atlas A2系列产品</term>|      ×     |
|<term>Atlas 200I/500 A2推理产品</term>|      ×     |
|<term>Atlas推理系列产品</term>|      ×     |
|<term>Atlas训练系列产品</term>|      ×     |

## 功能说明

### 算子功能

用于推理场景下的多头潜在注意力（Multi-Head Latent Attention，MLA）前处理。对输入 `token_x` 进行两路投影。

- Query 路径对输入做下投影和 RMSNorm，再做 MXFP8 动态量化，得到各头共享的 `query_norm` 及其反量化因子。上投影后，每个头分别计算吸收 Key 上投影权重后的 $q^N$ 和经过旋转位置编码（RoPE）的 $q^R$。
- Key 路径计算压缩表示 $c^{KV}$ 和旋转位置编码 $k^R$。将 $c^{KV}$ 分组量化后，按 `cache_index` 将量化值、旋转后的 Key 和反量化因子写入同一 KV Cache 槽位。

### 计算公式

输入记为 $x$，其中 token 数为 $T$，头数为 $N$，每头吸收前的 Query NoPE 维度为 $D$。下式的 $\mathrm{MX}(A,W)$ 表示带反量化因子的矩阵乘。激活和权重分别沿 K 轴每 32 个元素共享一个 E8M0 因子，使用 FP32 累加。记 $g(k)=\lfloor k/32\rfloor$，用 $S_A$ 和 $S_W$ 分别表示解码后的激活和权重因子。

```math
\mathrm{MX}(A,W)_{t,o}=\sum_{k=0}^{K-1}(A_{t,k}S_{A,t,g(k)})(W_{k,o}S_{W,o,g(k)}).
```

**RMSNorm 和 FP8 量化**。对长度为 L 的向量 z，归一化和按因子 s 量化的计算公式为

```math
\begin{aligned}
\mathrm{RMSNorm}(z,\gamma,\epsilon)_i &=
\frac{z_i\gamma_i}{\sqrt{\frac{1}{L}\sum_{j=0}^{L-1}z_j^2+\epsilon}},\\
\mathrm{Q8}(z,s)&=\mathrm{E4M3FN}\bigl(\mathrm{clip}(z/s,-448,448)\bigr).
\end{aligned}
```

**Query 下投影及归一化（MM1）**。尺度校正因子 $\alpha_q$ 对应 `qc_qr_scale`。

```math
c^Q=\alpha_q\,\mathrm{RMSNorm}\bigl(\mathrm{MX}(x,W^{DQ}),\gamma_{cq},\epsilon_{cq}\bigr).
```

**Query Norm 及其反量化因子**。对 FP32 的 $c^Q$ 逐行按 32 个通道分组。组 G 的最大绝对值为 $a_G$，非零组按下式计算。全零组的量化值和因子编码均置零。

```math
a_G=\max_{i\in G}|c^Q_i|,\qquad
s^Q_G=2^{\lfloor\log_2 a_G\rfloor-8},\qquad
\widehat c^Q_G=\mathrm{Q8}(c^Q_G,s^Q_G).
```

**Query 上投影与权重吸收（MM3、MM4）**。MM3 使用 $\widehat c^Q$ 及 $s^Q$ 进行投影。将结果按头拆分，前 D 维为 $q^C$，后 64 维为 $q^{R_0}$。

```math
[q^C,q^{R_0}]=\mathrm{reshape}_{T,N,D+64}
\left(\mathrm{BF16}\left(\mathrm{MX}(\widehat c^Q,W^{UQ,QR})\right)\right).
```

对第 t 个 token 的第 n 个头，MM4 将 $W^{UK}_n$ 乘到 Query 侧，另一路计算 RoPE。

```math
q^N_{t,n}=\mathrm{BF16}(q^C_{t,n}W^{UK}_n),\qquad
q^R_{t,n}=\mathrm{BF16}(\mathrm{RoPE}_t(q^{R_0}_{t,n})).
```

**Key 下投影、归一化及位置编码（MM2）**。投影结果沿末轴拆成 512 维与 64 维。尺度校正因子 $\alpha_{kv}$ 对应 `kc_scale`，仅作用于前 512 维的归一化结果。

```math
\begin{aligned}
[v,k^{R_0}] &= \mathrm{MX}(x,W^{DKV,KR}),\\
c^{KV} &= \alpha_{kv}\,\mathrm{RMSNorm}(v,\gamma_{ckv},\epsilon_{ckv}),\\
k^R_t &= \mathrm{BF16}(\mathrm{RoPE}_t(k^{R_0}_t)).
\end{aligned}
```

**KV Cache 量化**。将每行 $c^{KV}$ 分成 4 组，每组 128 个元素。按组计算 FLOAT 类型的反量化因子 $s^{KV}_G$ 和压缩 KV 的量化值 $k^C_G$。

```math
s^{KV}_G=\frac{\max(10^{-4},\max_{i\in G}|c^{KV}_i|)}{448},\qquad
k^C_G=\mathrm{Q8}(c^{KV}_G,s^{KV}_G).
```

**旋转位置编码**。Query 和 Key 均按偶、奇通道配对，以 FP32 计算并将结果按前后半区排列。令 $C$ 和 $S$ 分别表示 `rope_cos`、`rope_sin`，对 $0\le j\lt 32$ 有

```math
\begin{aligned}
\mathrm{RoPE}_t(z)_j &= z_{2j}C_{t,j}-z_{2j+1}S_{t,j},\\
\mathrm{RoPE}_t(z)_{j+32} &= z_{2j}S_{t,j+32}+z_{2j+1}C_{t,j+32}.
\end{aligned}
```

## 参数说明

以下为 [`run`](src/mla_prolog.py) 的参数。`T` 为 token 总数，`H` 为隐藏层维度，`R` 为 Query 压缩维度，`N` 为头数，`D` 为每头吸收前的 NoPE 维度，`U = N × (D + 64)`。`P` 为 KV Cache 页数，`S` 为每页槽位数。表中 Shape 均为逻辑形状。

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| --- | --- | --- | --- | --- |
| `token_x` | 输入 | 计算 Query 和 Key 的输入 *x*，Shape 为 `(T,H)`。 | FLOAT8_E4M3FN | ND |
| `weight_dq` | 输入 | Query 下投影权重 *W*<sup>DQ</sup>，Shape 为 `(H,R)`。 | FLOAT8_E4M3FN | ND、FRACTAL_NZ |
| `weight_uq_qr` | 输入 | Query 上投影与位置编码的联合权重 *W*<sup>UQ,QR</sup>，Shape 为 `(R,U)`。每头依次占 D 列和 64 列。 | FLOAT8_E4M3FN | ND、FRACTAL_NZ |
| `weight_uk` | 输入 | 吸收到 Query 侧的 Key 上投影权重 *W*<sup>UK</sup>，Shape 为 `(N,D,512)`。 | BFLOAT16 | ND |
| `weight_dkv_kr` | 输入 | KV 下投影与 Key 位置编码的联合权重 *W*<sup>DKV,KR</sup>，Shape 为 `(H,576)`。 | FLOAT8_E4M3FN | ND、FRACTAL_NZ |
| `gamma_cq` | 输入 | 计算 *c*<sup>Q</sup> 的 RMSNorm 权重 *γ*<sub>cq</sub>，Shape 为 `(R,)`。 | BFLOAT16 | ND |
| `gamma_ckv` | 输入 | 计算 *c*<sup>KV</sup> 的 RMSNorm 权重 *γ*<sub>ckv</sub>，Shape 为 `(512,)`。 | BFLOAT16 | ND |
| `rope_sin` | 输入 | 旋转位置编码的正弦参数，Shape 为 `(T,64)`，各头共享。 | BFLOAT16 | ND |
| `rope_cos` | 输入 | 旋转位置编码的余弦参数，Shape 为 `(T,64)`，各头共享。 | BFLOAT16 | ND |
| `kv_cache` | 输入/输出 | 分页存储的 KV Cache，Shape 为 `(P,S,1,656)`。按槽位原地更新并返回原张量。 | FLOAT8_E4M3FN | ND |
| `kr_cache` | 输入/输出 | Key 位置编码已存入 `kv_cache`，此处传入 Shape 为 `(0,)` 的空张量并原样返回。 | BFLOAT16 | ND |
| `cache_index` | 输入 | 每个 token 的线性缓存槽号，Shape 为 `(T,)`。负值跳过缓存写入。 | INT32、INT64 | ND |
| `scale_x` | 输入 | `token_x` 的反量化因子，Shape 为 `(T,H/32)`。 | FLOAT8_E8M0 | ND |
| `scale_w_dq` | 输入 | `weight_dq` 的反量化因子，Shape 为 `(R,H/32)`。 | FLOAT8_E8M0 | ND |
| `scale_w_uq_qr` | 输入 | `weight_uq_qr` 的反量化因子，Shape 为 `(U,R/32)`。 | FLOAT8_E8M0 | ND |
| `scale_w_dkv_kr` | 输入 | `weight_dkv_kr` 的反量化因子，Shape 为 `(576,H/32)`。 | FLOAT8_E8M0 | ND |
| `eps_cq` | 属性 | 计算 *c*<sup>Q</sup> 的 RMSNorm 精度补偿项 *ϵ*<sub>cq</sub>，默认值为 `1e-5`。 | FLOAT | - |
| `eps_ckv` | 属性 | 计算 *c*<sup>KV</sup> 的 RMSNorm 精度补偿项 *ϵ*<sub>ckv</sub>，默认值为 `1e-5`。 | FLOAT | - |
| `qc_qr_scale` | 属性 | Query 归一化后的尺度校正因子 *α*<sub>q</sub>，在 MXFP8 量化前生效，默认值为 `1.0`。 | FLOAT | - |
| `kc_scale` | 属性 | 压缩 KV 归一化后的尺度校正因子 *α*<sub>kv</sub>，仅作用于压缩 KV 分量，默认值为 `1.0`。 | FLOAT | - |
| `query_layout` | 属性 | Query 输出布局，默认值为 `0`。`0` 表示分开输出，`1` 表示沿末轴合并输出。 | INT | - |
| `weight_layout` | 属性 | 三路 MXFP8 权重的存储格式，默认值为 `0`。`0` 表示 ND，`1` 表示 FRACTAL_NZ。 | INT | - |
| `query` | 输出 | 分开输出时为 *q*<sup>N</sup>，Shape 为 `(T,N,512)`。合并输出时为 [*q*<sup>N</sup>, *q*<sup>R</sup>]，Shape 为 `(T,N,576)`。 | BFLOAT16 | ND |
| `query_rope` | 输出 | 分开输出时为 *q*<sup>R</sup>，Shape 为 `(T,N,64)`。合并输出时 Shape 为 `(0,)`。 | BFLOAT16 | ND |
| `dequant_scale_q_nope` | 输出 | Query 以 BFLOAT16 输出，无需反量化，返回 Shape 为 `(0,)` 的空张量。 | FLOAT | ND |
| `query_norm` | 输出 | 量化后的 *ĉ*<sup>Q</sup>，同时用于 Query 上投影，Shape 为 `(T,R)`。 | FLOAT8_E4M3FN | ND |
| `dequant_scale_q_norm` | 输出 | `query_norm` 的分组反量化因子 *s*<sup>Q</sup>，Shape 为 `(T,R/32)`。 | FLOAT8_E8M0 | ND |

正常执行时返回 `(query, query_rope, kv_cache, kr_cache, dequant_scale_q_nope, query_norm, dequant_scale_q_norm)`。其中 `kv_cache` 和 `kr_cache` 与传入的对象相同。

### 权重与反量化因子排布

对逻辑形状为 `(K,O)` 的权重，K 为归约维度，O 为输出列数。`weight_dq`、`weight_uq_qr`、`weight_dkv_kr` 使用相同的 `weight_layout`。`weight_uk` 始终使用 ND。

| `weight_layout` | 权重格式 | 权重传入方式 | 权重反量化因子的 Shape 与格式 |
| --- | --- | --- | --- |
| `0` | ND | 二维张量 `(K,O)` | `(O,K/32)`，ND |
| `1` | FRACTAL_NZ | 逻辑 Shape 为 `(K,O)` 的格式 29 张量，或连续的四维打包张量 `(O/32,K/16,16,32)` | `(O,K/32)`，ND |

使用 `torch_npu.npu_format_cast(weight, 29)` 可将二维 ND 权重转换为格式 29。手工打包时，先将 ND 权重重排为 `(K/16,16,O/32,32)`，再按 `(2,0,1,3)` 置换维度并连续化。仅改变 Shape 会导致权重顺序错误。

### 量化与缓存格式

当前实现固定使用 MXFP8 投影、BFLOAT16 Query 及按 token 分组量化的 KV Cache。对应 `MlaPrologV3` 的 `weight_quant_mode=3`、`query_quant_mode=0`、`kv_cache_quant_mode=3`、`ckvkr_repo_mode=1`、`quant_scale_repo_mode=1`、`tile_size=128`，调用 `run` 时无需传入这些模式参数。

FLOAT8_E4M3FN、FLOAT8_E8M0 和 BFLOAT16 分别对应 `torch.float8_e4m3fn`、`torch.float8_e8m0fnu` 和 `torch.bfloat16`。E8M0 的有效编码 e 对应反量化因子 $2^{e-127}$。`kv_cache` 使用 FLOAT8_E4M3FN 张量承载混合类型数据，每个槽位占 656 字节。

| 字节区间（左闭右开） | 内容 | 数据类型 | 元素个数 |
| --- | --- | --- | ---: |
| `[0,512)` | 压缩 KV 的量化值 *k*<sup>C</sup> | FLOAT8_E4M3FN | 512 |
| `[512,640)` | 旋转后的 Key *k*<sup>R</sup> | BFLOAT16 | 64 |
| `[640,656)` | KV 反量化因子 *s*<sup>KV</sup> | FLOAT | 4 |

## 约束说明

- **Shape 约束**
  - 仅支持将批次维和序列维合并为 T 的输入，`T >= 0`。`B` 表示请求数，调用时无需传入。`token_x`、`scale_x`、`rope_sin`、`rope_cos` 和 `cache_index` 的首维必须一致。
  - H 为 32 的倍数。Query 归一化每次处理 64 个通道，R 取不超过 2048 的正整数且为 64 的倍数。KV 压缩维度固定为 512，RoPE 维度固定为 64。
  - `weight_layout=1` 时，三路 MXFP8 权重的 K 为 16 的倍数，O 为 32 的倍数。切换权重格式时，反量化因子仍按 ND 传入。
  - `query_layout=1` 时，`query[..., :512]` 存放 NoPE 分量，`query[..., 512:]` 存放 RoPE 分量。两种布局均返回 `query_norm` 和 `dequant_scale_q_norm`。

- **数据类型与取值约束**
  - 所有张量须位于同一 NPU。`rope_sin` 和 `rope_cos` 必须成对传入，`kr_cache` 必须传入空张量。
  - 输入及反量化因子应为有限值。`eps_cq` 和 `eps_ckv` 应为有限正数。`qc_qr_scale` 和 `kc_scale` 应为有限值。四个属性在设备端均以 FP32 计算。
  - `query_layout` 和 `weight_layout` 的取值均为 `0` 或 `1`。16 个输入张量均须传入。6 个属性可省略，省略时采用参数表中的默认值。

- **KV Cache 约束**
  - T 大于 0 时至少提供一个缓存槽位。有效槽号 i 对应第 `i // S` 页的第 `i % S` 个槽位。测试用例使用 `S=128`。
  - 调用方须保证非负槽号位于 `[0,P*S)` 且在同次调用内互不重复。算子不检查索引上界和重复写入。负槽号仅跳过该行的缓存写入，仍计算 Query。未命中的槽位保持原值。
  - T、`P*S` 和索引值须在 INT32 表示范围内。建议使用连续的 `kv_cache` 和连续的 INT32 索引，减少非连续缓存回拷和索引类型转换。

- **空输入与输出复用约束**
  - `T=0` 时返回空的逐 token 输出，保留原缓存，不启动内核。
  - 连续使用同一组张量对象调用时，命中启动参数缓存可能复用输出缓冲。若需跨调用保留结果，请在下次调用前执行 `clone()`。

下表列出实测覆盖的主要模型规格，其他规格需单独验证。

| 场景 | H | R | N | D | U | `query_layout` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DCP | 7168 | 1536 | 12 | 128 | 2304 | 0 |
| LTP | 7168 | 1536 | 96 | 128 | 18432 | 1 |
| H6144（含 Prefill、Decode） | 6144 | 2048 | 64 | 192 | 16384 | 0 |

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| --- | --- | --- |
| Python API | [LTP 调用示例](#ltp-调用示例) | 通过 [`mla_prolog.run`](src/mla_prolog.py) 传入 PyTorch 张量，计算 Query 并原地更新 KV Cache。 |
| Python API 预编译 | [动态 token 数](#动态-token-数) | 通过 `run(..., compile_only=True)` 准备编译产物，不启动 MLA 内核，不写入 KV Cache。 |

按原有顺序显式传入全部属性的调用方式保持不变。只传入 16 个张量时，权重按 ND 读取，Query 的 NoPE 和 RoPE 分开输出。可用关键字单独覆盖属性，例如 LTP 合并输出需指定 `query_layout=1`，使用 NZ 权重需指定 `weight_layout=1`。

`compile_only` 是 Python API 的预编译开关，仅支持关键字传参，默认值为 `False`。设为 `True` 时只准备或复用编译产物，返回 `None`，不执行 MLA 计算，也不更新缓存。预编译要求 `T > 0`，传入空样例会抛出 `ValueError`。

### LTP 调用示例

加载 CANN 环境并安装匹配的 PyTorch、torch_npu 和 CATLASS Python 后，从仓库根目录将算子源码目录加入模块搜索路径。

```bash
export PYTHONPATH="$PWD/csrc/kernels/attention/mla_prolog_opt/src${PYTHONPATH:+:$PYTHONPATH}"
```

以下示例使用真实 NZ 权重格式。B=9，每个请求 4 个 token，T=36。每个请求使用一页缓存，写入页内第 0 至 3 号槽位。示例以常量构造输入，便于验证接口。接入模型时需换成模型权重、输入对应的量化因子和位置编码。

```python
import torch
import torch_npu
from mla_prolog import run

torch.npu.set_device(0)
device = "npu:0"
B, S, T = 9, 128, 36
H, R, N, D = 7168, 1536, 96, 128
U = N * (D + 64)

def fp8(*shape):
    # E4M3FN 的 0x20 表示 0.125
    return torch.full(shape, 0x20, device=device, dtype=torch.uint8).view(torch.float8_e4m3fn)

def scale(*shape):
    # E8M0 的 127 表示 1.0
    return torch.full(shape, 127, device=device, dtype=torch.uint8).view(torch.float8_e8m0fnu)

def bf16(*shape):
    return torch.ones(shape, device=device, dtype=torch.bfloat16)

def nz(k, o):
    return torch_npu.npu_format_cast(fp8(k, o), 29)

slots = (torch.arange(B)[:, None] * S + torch.arange(T // B)).reshape(-1)
cache = torch.zeros((B, S, 1, 656), device=device, dtype=torch.uint8).view(torch.float8_e4m3fn)
args = dict(
    token_x=fp8(T, H),
    weight_dq=nz(H, R), weight_uq_qr=nz(R, U),
    weight_uk=bf16(N, D, 512), weight_dkv_kr=nz(H, 576),
    gamma_cq=bf16(R), gamma_ckv=bf16(512),
    rope_sin=torch.zeros_like(bf16(T, 64)), rope_cos=bf16(T, 64),
    kv_cache=cache, kr_cache=bf16(0), cache_index=slots.to(device),
    scale_x=scale(T, H // 32), scale_w_dq=scale(R, H // 32),
    scale_w_uq_qr=scale(U, R // 32), scale_w_dkv_kr=scale(576, H // 32),
    eps_cq=1e-5, eps_ckv=1e-5, qc_qr_scale=1.0, kc_scale=1.0,
    query_layout=1, weight_layout=1,
)

run(**args, compile_only=True)
query, query_rope, kv, kr, q_scale, q_norm, norm_scale = run(**args)
assert query.shape == (T, N, 576) and query_rope.numel() == 0
assert kv is cache and kr is args["kr_cache"] and q_scale.numel() == 0
assert q_norm.shape == (T, R) and norm_scale.shape == (T, R // 32)
```

### 动态 token 数

同一进程内，固定设备、核数、模型维度、数据类型、权重布局及 Query 布局后，所有非空 T 共享一个 CATLASS 编译对象。切换 Decode 和 Prefill、跨越分块阈值、改变 KV 缓存页数均复用该对象。每次按实际 T 分配输出和临时空间。空输入直接返回空输出，不编译也不启动内核。

若希望首个请求也避开编译开销，可在每个推理进程选定设备、准备好权重后，以任意合法的非空样例预编译一次。下例的 `example_args` 和 `request_args` 均按参数表顺序传入 16 个张量及所需的后续属性，预编译和推理时须使用相同的权重布局与 Query 布局。变更 T 时，需同步调整 `token_x`、`scale_x`、`rope_sin`、`rope_cos`、`cache_index` 的首维，并确保缓存能容纳新的槽号。

```python
from mla_prolog import run  # 将本算子的 src 目录加入 Python 模块搜索路径

run(*example_args, compile_only=True)  # 返回 None，不启动 MLA 内核，不写 KV 缓存
outputs = run(*request_args)           # 可以使用与样例不同的 T
```

未预编译时，首次非空调用触发编译。更换模型维度或切换 ND/NZ、分开/合并输出等会创建独立实例。改变 T 后仍需绑定本次输入地址和工作区。此处的复用范围是 CATLASS 内核，不涵盖上层框架的图编译、图捕获或请求调度。

## 实现方案

### 融合计算与数据流

1. **动态绑定**　Host 按实际长度准备完整的连续存储，通过固定形状的首行视图传入 GM 基址。参数区前六个字存放 FP32 归一化常数，最后两个字按 INT32 存放实际 T 和缓存槽数。Cube 与 Vector 依据这两个值和编译期行宽还原完整视图。Query 量化结果和 scale 的字节视图分别复用各自的输出地址。三路 NZ 权重保持静态二维视图，内核恢复 zN 布局。
2. **输入投影**　一次 C1V2 MIX 启动内，Cube 和 Vector 读取相同的实际 T 选择分块及同步方式。互斥分支复用片上缓冲。MM1、MM2 工作区按实际 Split-K 份数分配，内核将一维存储还原为对应行宽。分 K 时由 Vector 合并 FP32 部分和后归一化。
3. **Query 计算**　Vector 计算 RMSNorm，每 32 个通道量化为 E4M3 和 E8M0 scale。Cube 上投影得到 Qc 和 Qr，再用 BF16 Qc 与 `weight_uk` 相乘。分头流水路径用事件通知 Vector 旋转 Qr，连续行块循环使用三个事件槽。LTP 直接写入 576 维输出的对应区域。
4. **KV 更新**　Vector 归一化 Ckv，按 128 通道分组量化，对 Kr 应用 RoPE。每个有效槽写入 512 字节 FP8 Ckv、128 字节 BF16 Kr 和 16 字节 FP32 scale。

### 动态长度与静态权重

编译对象、启动参数和模型张量描述符分别复用。推理张量没有版本计数时，完整启动参数每次重新绑定。换 T 时按新长度准备工作区、输出和输入视图。已编译内核继续复用。

`_weight_binding` 将模型固定的 K、输出列数和 NZ 步长保留为编译期常量，减少各核在首个矩阵乘前的地址计算。`_prepare_scale_a` 和 `_prepare_scale_b` 在设备上处理量化因子，避免为对齐分组而往返主机。`run` 在持锁期间复用工作区，执行后同步设备再返回。

对于连续的三路 MXFP8 权重、BF16 `weight_uk` 和两路 RMSNorm 的 gamma，`_model_view` 按用途和张量对象保留零拷贝描述符。命中前核对对象身份、地址、形状、步长、类型、设备、存储格式及可用的版本号。推理张量的视图与原张量共享存储，原地写入的值对内核可见。使用弱引用在原张量释放时删除对应条目。非连续张量走原有构造路径，需转换的 scale 和按请求创建的输出不进入该缓存。持续复用同一批权重对象时可节省绑定开销。若每次调用都新建权重对象，无法命中这些条目。

### 按形状分块与片上复用

`_dispatch` 在设备端按实际 T 选择计算路径。下表列出 32 个 Cube 核下的主要分支。M、K 后的数字分别表示分块的行数和归约维度大小。

| 场景 | 输入投影 | 上投影与吸收 |
| --- | --- | --- |
| H7168 / R1536 / DCP 12 头 | T≤256 时两路 Split-K | 按 T 选 M32、64、128、256，T>256 使用循环事件槽 |
| H7168 / R1536 / LTP 96 头 | T≤256 时两路 Split-K，MM1 在 T≤64 时用 K256 与 K192 两个 L0 槽，在 T=65–128 时用两个 K256 槽 | T≤32 时六个 Q 面板常驻 L0A，T≤64 时 Q 在 L1 复用。T=65–128 时缓存六个 K256 面板。T>128 使用 M256 |
| H6144 / R2048 / 64 头 / D192 拆分输出 | T≤8 的 Cq 使用 Split-K，T>128 使用 M256 并提前通知 Qnorm | T≤128 时每个 Cube 处理两个 head，T=65–80 分开存放上投影与吸收的 L0C 结果。T>128 在 L1 复用 Wuk，T=904 预取下一 head 权重 |

### Cube 与 Vector 流水

以 LTP T=32、B=8 为例，MM1 的 1536 列按 128 列分为 12 块，MM2 的 576 列按 192 列分为 3 块。两者均将 K=7168 平分为两段。`_mx_tiles` 将 MM1 的 24 个任务分配给 Cube 0–23，将 MM2 的 6 个任务分配给 Cube 24–29。两路可并行执行，各自的两个 FP32 部分和写入不同区域。

LTP T≤64 的 MM1 每个参与计算的 Cube 处理 128 列、K=3584。GM 到 L1 保留四次 K896 搬运。每个 K896 面板在 L0 按 K256、K192、K256、K192 的顺序计算。两块 B 数据分别占 32 KiB、24 KiB，各自配有就绪和释放事件。MTE1 可以在 Cube 计算当前块时装入下一块，缩短 MMAD 之间的等待。MX scale 随数据按 8 组和 6 组切分。MM2 仍按 192 列、K256 计算。

`_schedule` 将计算和数据搬运按依赖关系交叠。

- **提前启动 Query 归一化**。Vector 在投影期间准备 gamma 与归一化参数。短 LTP（T≤128）和 H6144 长序列（T>128）在 MM1 的 Fixpipe 写回完成后，通过 `cq_for_norm` 通知 Vector。此时 Query 分支即可处理部分和及 RMSNorm，无需等到 MM2 写回完成。
- **重叠 KV 更新与上投影**。MM2 与 Query 量化都完成后，Vector 处理 KV 的归一化、RoPE 和缓存更新，Cube 同时执行 MM3。分头路径按就绪事件交接 Qr，Vector 旋转 Qr 时，Cube 可继续执行 MM4。Fixpipe 和 Vector 各自写入最终位置，合并输出无需单独拼接。
- **预取下一头权重**。短 LTP 和部分 H6144 Decode 路径利用当前头的吸收计算和写回时间，预取下一头的 MM3 权重及 scale。H6144 Prefill 则按行块复用 MM4 的 BF16 权重，减少从 GM 重复读取同一头权重的次数。

## 动态版本验证

Ascend 950DT 上的 38 条基础用例、原 56 条 NZ 测试记录和 84 次变长边界调用通过精度检查。DCP、LTP、H6144 分别以 T=1、32、1 预编译，每组只调用一次 `tla.compile`。覆盖空输入、跨分块阈值、长度回切、负索引、非连续缓存和 ND/NZ 权重。后续新增的 LTP T=36、B=9 也通过了七项返回值和未写入缓存槽位的检查。

H6144 在空编译缓存下以 T=1 预编译，用时 13.37 秒。随后依次调用 T=1、6、80、129、904、2048、6，未再次编译，内核文件和修改时间保持不变。此处只计 `tla.compile`，未计入模块导入与模板准备。建议在模型加载阶段预编译。

此前额外的 H6144 T=2048 随机输入测试中，有一组的归一化绝对最大值接近 2。设备和 PyTorch 参考对该组给出了相邻的 E8M0 指数，导致 Query 量化值和 scale 超出逐项阈值。当时两版在这条输入上的七项返回值逐字节一致。本轮没有重跑该随机输入。下表的标准测试集不包含这条额外输入。

## 变长调用开销

对照版本为 `418cc13`。每组固定模型，预编译后按正序和反序轮换 8 个 T，逐次调用 `run()` 并同步设备。每版每组共 1,920 次计时，表中为单次平均耗时，包含 Python 参数绑定与设备执行，不含输入准备和编译。普通张量与 `torch.inference_mode()` 分开测试。两组权重测试交替使用数值相同、存储地址不同的模型张量。此项测试只覆盖算子调用，模型整体吞吐还取决于调度和其他算子。

| 场景 | 模式 | 418cc13（µs） | 本版（µs） | 耗时降幅 |
| --- | --- | ---: | ---: | ---: |
| LTP | 普通张量 | 887.17 | 742.92 | 16.26% |
| LTP | 推理模式 | 1002.28 | 876.45 | 12.55% |
| DCP | 普通张量 | 886.07 | 741.24 | 16.34% |
| DCP | 推理模式 | 1005.93 | 881.64 | 12.36% |
| H6144 | 普通张量 | 954.57 | 812.53 | 14.88% |
| H6144 | 推理模式 | 1133.39 | 1004.42 | 11.38% |
| LTP | 交替使用两组权重 | 863.90 | 718.46 | 16.84% |

- LTP 的 T 序列为 1、32、64、96、128、256、512、33。
- DCP 的 T 序列为 1、7、32、64、128、129、256、512。
- H6144 的 T 序列为 1、6、20、60、100、512、904、2048。

固定输入重复调用时，原有启动参数已可复用。短 LTP 的 18 条记录在 5 轮同步测试中平均耗时从 116.43 µs 变为 116.33 µs，差异小于轮间波动。

## 动态版本实测性能

下表汇总 Ascend 950DT 上的 57 条 NZ 用例。对标实现为 CANN 9.3 `MlaPrologV3` 和 cannbot-dsl 0.8.4 `quant_mla_prolog`。设备耗时已计入对齐 Query 布局所需的拆分或合并操作。T 为总 token 数，B 为映射分页 KV 缓存的请求数。

- 原 56 条用例中，CATLASS Python 与 `418cc13` 在同一卡上进行两轮交替测试，第二轮反转起始版本。每版每例共 64 个有效设备样本，取中位数。两版的设备二进制逐例相同，配对耗时差的 95% 自助法区间均包含零。两套对标数据沿用相同规格的历史实测结果。
- 新增 LTP T=36、B=9 时，三种实现均在同一卡上按组轮换实测，每种实现取 64 个设备样本的中位数。设备耗时不含编译、Python 绑定及主机同步。该例另测的同步调用均值为 CATLASS Python 136.34 µs、CANN 106.57 µs、cannbot-dsl 1643.79 µs。设备耗时与同步调用耗时的排序可能不同。

**指标口径**。用 t 表示对齐后的设备耗时（秒），下式中的算力和带宽使用相同设备上的标定值。

- MFU 统计四次矩阵乘。`F_MX = 2T × (H×R + H×576 + R×U)`，`F_BF16 = 2T × N×D×512`。`MFU = (F_MX / 857.36e12 + F_BF16 / 430.72e12) / t`。
- 有效 MBU 按逻辑输入与必要输出的字节数计算，`MBU = 必需读写字节数 / (3.260274e12 × t)`。每次调用的权重和输入各计一次，缓存仅计有效写入的槽位，排除中间结果和重复搬运。Qnorm 关闭时不计其输出及 scale 字节数。
- 相对提升按 `(对标耗时 − 本版耗时) / 对标耗时 × 100%` 计算，负值表示本版更慢。指标和提升百分比使用舍入前的耗时。两套对标的 Query 与 Qnorm 在本参考实现的精度阈值下存在差异，表中对标结果仅用于设备耗时比较。

57 条记录中有 52 条的 CATLASS Python 设备耗时同时低于两个对标值，分布为 DCP 18/18、LTP 23/23、原 H6144 3/5、H6144 Prefill 5/5、H6144 Decode 3/6。短 LTP（T≤128）的 19 条记录中有 3 条 MBU 达到 80%。H6144 Prefill 有 2/5 条 MFU 达到 75%，Decode 有 1/6 条 MBU 达到 70%。

### DCP

| T | B | CATLASS Python 耗时（µs） | CATLASS Python MFU | CATLASS Python MBU | CANN 耗时（µs） | 相对 CANN 提升 | cannbot-dsl 耗时（µs） | 相对 cannbot-dsl 提升 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 14.928 | 0.32% | 42.87% | 17.602 | 15.20% | 24.921 | 40.10% |
| 1 | 64 | 14.816 | 0.32% | 43.19% | 17.351 | 14.61% | 25.101 | 40.97% |
| 7 | 8 | 15.607 | 2.12% | 41.28% | 17.755 | 12.10% | 27.248 | 42.72% |
| 32 | 1 | 18.527 | 8.16% | 35.76% | 20.698 | 10.49% | 29.438 | 37.06% |
| 32 | 64 | 18.504 | 8.17% | 35.80% | 20.864 | 11.31% | 29.610 | 37.51% |
| 64 | 1 | 20.955 | 14.42% | 32.72% | 25.426 | 17.58% | 36.048 | 41.87% |
| 64 | 8 | 20.899 | 14.46% | 32.81% | 25.860 | 19.18% | 36.438 | 42.64% |
| 64 | 64 | 20.955 | 14.42% | 32.72% | 26.038 | 19.52% | 36.159 | 42.05% |
| 128 | 1 | 27.565 | 21.93% | 26.57% | 36.483 | 24.44% | 39.370 | 29.99% |
| 128 | 16 | 27.635 | 21.87% | 26.50% | 36.221 | 23.70% | 40.180 | 31.22% |
| 128 | 64 | 27.991 | 21.59% | 26.16% | 36.215 | 22.71% | 40.295 | 30.54% |
| 129 | 7 | 33.010 | 18.45% | 22.21% | 47.631 | 30.70% | 46.470 | 28.97% |
| 256 | 1 | 42.738 | 28.29% | 19.31% | 65.802 | 35.05% | 47.674 | 10.35% |
| 256 | 32 | 43.029 | 28.09% | 19.18% | 65.873 | 34.68% | 48.767 | 11.77% |
| 256 | 64 | 42.775 | 28.26% | 19.30% | 65.808 | 35.00% | 47.732 | 10.39% |
| 511 | 63 | 68.347 | 35.31% | 14.79% | 125.161 | 45.39% | 74.999 | 8.87% |
| 512 | 1 | 68.481 | 35.31% | 14.77% | 125.183 | 45.30% | 74.757 | 8.40% |
| 512 | 64 | 68.328 | 35.38% | 14.81% | 125.487 | 45.55% | 75.136 | 9.06% |

### LTP

| T | B | CATLASS Python 耗时（µs） | CATLASS Python MFU | CATLASS Python MBU | CANN 耗时（µs） | 相对 CANN 提升 | cannbot-dsl 耗时（µs） | 相对 cannbot-dsl 提升 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 20.133 | 0.65% | 87.62% | 27.953 | 27.97% | 32.079 | 37.24% |
| 1 | 24 | 19.840 | 0.66% | 88.92% | 27.729 | 28.45% | 31.749 | 37.51% |
| 1 | 64 | 20.027 | 0.65% | 88.09% | 28.767 | 30.38% | 32.002 | 37.42% |
| 32 | 1 | 23.642 | 17.67% | 79.46% | 35.623 | 33.63% | 34.460 | 31.39% |
| 32 | 8 | 23.981 | 17.42% | 78.34% | 34.974 | 31.43% | 34.777 | 31.04% |
| 32 | 24 | 24.758 | 16.88% | 75.88% | 35.177 | 29.62% | 34.580 | 28.40% |
| 32 | 64 | 24.410 | 17.12% | 76.96% | 35.210 | 30.67% | 35.025 | 30.31% |
| 33 | 7 | 26.514 | 16.25% | 71.00% | 37.055 | 28.45% | 37.044 | 28.43% |
| 36 | 9 | 26.621 | 17.66% | 71.13% | 36.498 | 27.06% | 37.160 | 28.36% |
| 64 | 1 | 30.276 | 27.60% | 65.96% | 45.790 | 33.88% | 38.667 | 21.70% |
| 64 | 16 | 30.874 | 27.07% | 64.68% | 43.817 | 29.54% | 40.084 | 22.98% |
| 64 | 64 | 30.398 | 27.49% | 65.69% | 41.875 | 27.41% | 40.563 | 25.06% |
| 96 | 1 | 33.032 | 37.95% | 64.03% | 56.841 | 41.89% | 53.111 | 37.80% |
| 96 | 24 | 32.650 | 38.39% | 64.78% | 54.764 | 40.38% | 52.011 | 37.22% |
| 96 | 64 | 32.617 | 38.43% | 64.85% | 56.098 | 41.86% | 49.535 | 34.15% |
| 127 | 24 | 37.285 | 44.47% | 59.80% | 66.256 | 43.72% | 50.954 | 26.83% |
| 128 | 1 | 37.215 | 44.91% | 60.02% | 63.100 | 41.02% | 51.250 | 27.39% |
| 128 | 32 | 37.286 | 44.82% | 59.90% | 64.347 | 42.06% | 50.691 | 26.44% |
| 128 | 64 | 37.239 | 44.88% | 59.98% | 65.394 | 43.05% | 52.325 | 28.83% |
| 256 | 16 | 70.892 | 47.15% | 38.18% | 120.504 | 41.17% | 73.984 | 4.18% |
| 511 | 63 | 133.526 | 49.97% | 27.33% | 234.743 | 43.12% | 146.519 | 8.87% |
| 512 | 1 | 133.368 | 50.13% | 27.39% | 239.550 | 44.33% | 145.787 | 8.52% |
| 512 | 64 | 132.945 | 50.29% | 27.47% | 234.230 | 43.24% | 146.380 | 9.18% |

### H6144 / R2048 / N64 / D192

Qnorm 表示调用方是否需要 `query_norm` 和 `dequant_scale_q_norm`。关闭时由测试侧丢弃这两项，`run` 仍执行完整计算并返回七元组。

| T | Qnorm | CATLASS Python 耗时（µs） | CATLASS Python MFU | CATLASS Python MBU | CANN 耗时（µs） | 相对 CANN 提升 | cannbot-dsl 耗时（µs） | 相对 cannbot-dsl 提升 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 开启 | 24.960 | 0.58% | 78.52% | 24.754 | -0.84% | 33.410 | 25.29% |
| 6 | 开启 | 24.450 | 3.56% | 80.68% | 25.684 | 4.80% | 35.736 | 31.58% |
| 6 | 关闭 | 25.373 | 3.43% | 77.73% | 24.792 | -2.35% | 34.831 | 27.15% |
| 904 | 开启 | 200.831 | 65.31% | 21.22% | 370.497 | 45.79% | 304.543 | 34.05% |
| 2048 | 开启 | 399.602 | 74.36% | 17.96% | 785.384 | 49.12% | 688.983 | 42.00% |

### H6144 Prefill

B=1，单请求连续写入分页 KV 缓存。T2048 与原 H6144 T2048 输入规格相同，为单独复测。

| T | B | CATLASS Python 耗时（µs） | CATLASS Python MFU | CATLASS Python MBU | CANN 耗时（µs） | 相对 CANN 提升 | cannbot-dsl 耗时（µs） | 相对 cannbot-dsl 提升 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 1 | 127.166 | 58.42% | 25.65% | 198.694 | 36.00% | 167.365 | 24.02% |
| 1024 | 1 | 218.215 | 68.09% | 20.93% | 394.673 | 44.71% | 327.258 | 33.32% |
| 2048 | 1 | 401.126 | 74.08% | 17.89% | 787.833 | 49.08% | 689.502 | 41.82% |
| 4096 | 1 | 788.657 | 75.36% | 15.72% | 1578.716 | 50.04% | 1372.507 | 42.54% |
| 8192 | 1 | 1550.138 | 76.68% | 14.73% | 3197.556 | 51.52% | 2688.889 | 42.35% |

### H6144 Decode

B=T，每个请求写入一枚 token，分别占用一个缓存页。

| T | B | CATLASS Python 耗时（µs） | CATLASS Python MFU | CATLASS Python MBU | CANN 耗时（µs） | 相对 CANN 提升 | cannbot-dsl 耗时（µs） | 相对 cannbot-dsl 提升 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 21.886 | 0.66% | 89.55% | 24.471 | 10.57% | 34.496 | 36.56% |
| 20 | 20 | 29.816 | 9.73% | 67.36% | 28.821 | -3.45% | 37.352 | 20.18% |
| 40 | 40 | 33.212 | 17.48% | 62.01% | 31.279 | -6.18% | 41.440 | 19.86% |
| 60 | 60 | 36.793 | 23.66% | 57.36% | 35.559 | -3.47% | 43.752 | 15.91% |
| 80 | 80 | 36.924 | 31.44% | 58.53% | 40.888 | 9.69% | 58.222 | 36.58% |
| 100 | 100 | 40.739 | 35.62% | 54.30% | 47.227 | 13.74% | 59.373 | 31.38% |

## 性能测试流程

1. 准备 Ascend 950 设备及匹配的 CANN、PyTorch、torch_npu 和 CATLASS Python 环境，加载交付入口。源码摘要见 [`solution.json`](solution.json)。
2. 按表中的 T、B 构造输入。DCP 使用 12 个 head 和分开输出，LTP 使用 96 个 head 和合并输出。H6144 用例使用 64 个 head、192 维的 Qc 和拆分输出。Qnorm 关闭时，测试在交付算子完整执行后丢弃 Qnorm 和 scale，并将生成它们的代价计入执行时间。固定随机种子、输入精度、权重布局与缓存索引。同一用例对各实现使用相同输入，并保留独立的 KV 缓存供原地更新。
3. 先核对七项返回值、输出形状与未写入的缓存槽位。完成编译和布局准备后，预热 10 次。两版 CATLASS Python 交替测试时，按 ABBA 和 BAAB 交替采集 16 组，交换起始版本再做一轮。新增三方测试时，每种实现连续运行 8 次再轮换，正反序各采集 32 次。两种测法均取每版 64 次有效设备调用的中位数。若对标需要拆分或合并 Query，先合计该次调用对应的设备操作耗时，再统计中位数。
4. 另外在同一进程内统计 `tla.compile` 调用次数。固定模型维度和布局，先用一个非空 T 预编译，再用不同 T 和 KV 容量交替调用。逐次确认产物对象相同、输出和缓存正确、编译计数保持为 1。
5. 在同一设备上测量可达内存带宽和 MXFP8、BF16 算力，按相同口径计算 MFU、MBU 及相对提升。若同时采集端到端耗时，应在关闭 profiler 时单独测量同步调用。
