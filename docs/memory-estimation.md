# 显存估算

## 目的

显存估算器判断给定配置（模型 + 精度 + TP + PP + Batch 参数）是否能装入 GPU 显存。这是首要剪枝条件 — 不满足的配置直接丢弃。

## 组成部分

推理过程中 GPU 显存由三大部分消耗：

```
┌─────────────────────────────────────────┐
│           GPU 显存布局                    │
├─────────────────────────────────────────┤
│  模型权重           （静态）              │
│  KV Cache          （动态）              │
│  运行时开销         （半静态）            │
│  安全余量           （10%）              │
└─────────────────────────────────────────┘
```

## 公式

### 模型权重显存（每卡）

```
weight_per_gpu = 参数量 × 每参数字节数 / TP / PP
```

每参数字节数：
| 精度 | 字节数 |
|------|--------|
| bf16/fp16 | 2 |
| fp8/int8  | 1 |
| int4      | 0.5 |

示例：Qwen3-32B，FP8，TP=4，PP=1
```
32 × 10⁹ × 1 / 4 / 1 = 8 × 10⁹ 字节 ≈ 7.45 GB 每卡
```

### KV Cache 显存（每卡）

每个 Token 在 KV Cache 中占用：
```
kv_per_token = 2 × num_layers × num_kv_heads × head_dim × kv_dtype_bytes / TP / PP
```

因子 2 是因为 K 和 V 两个张量；PP 切分后每卡仅持有 `num_layers/PP` 层，故一并除以 PP。
`kv_dtype=auto` 时 `kv_dtype_bytes` 跟随模型权重精度（fp8 权重 → 1 byte，bf16 → 2 bytes）。

KV Cache 总量：
```
kv_total = kv_per_token × max_num_seqs × context_length
```

其中 `context_length` 设为 `min(input_p99 + output_p99, max_model_len)`。

取 `min` 的另一半后果同样要写明：当 `input_p99 + output_p99 > max_model_len` 时，超窗请求在后端会被截断或直接拒绝，方案的延迟 / 吞吐 / 显存只对「装得下」的那部分流量成立。plan 报告与 `plan` 终端摘要都会点名这一条（`P99 输入 + P99 输出 = 5000 token 已超过 max_model_len=4096 …`；数值保留必要小数，4096.01 不会取整成 4096 而看不出越界）——它比任何 SLO 超出都更根本：SLO 说的是慢，这条说的是跑不完。

> 这个 `context_length` 决定了「峰值显存」到底是什么：它是**观测负载下的峰值**，不是最坏情况的上界。同一方案在接近 `max_model_len` 的请求下，单序列 KV 会比假设值大好几倍。因此方案记录 `kv_sizing_context_tokens`，plan 报告在 `## Memory Estimation` 写出这个数字，并在它小于窗口长度时显式告警「显存余量不是最坏情况上界」，`## Unverified Assumptions` 同步声明这条口径——只给「每 token 多少字节」和「峰值 56.5 GB、余量 29%」而省略上下文长度，等于把典型值当上界读。`plan` 的终端摘要同样打印「显存余量 77.8% 不是最坏情况上界：它按 5465 token/序列 估算…约为假设值的 6.0 倍…几条并发的长上下文请求就能吃光余量并 OOM」——这一条尤其不能只留在报告里，因为规划侧藏起来的正是 reconcile 侧的第一优先级信号（OOM 会直接触发降并发）。

示例：Qwen3-32B，TP=4，bf16 KV，64 并发 × 7000 上下文
```
kv_per_token = 2 × 64 × 8 × 128 × 2 / 4 = 65,536 字节
kv_total = 65,536 × 64 × 7000 ≈ 27.3 GB
```

### 运行时开销

固定估算，覆盖：
- 前向传播中的激活内存
- CUDA Graph 捕获缓冲区
- 框架内部缓冲区（vLLM/SGLang 调度器、Tokenizer 等）
- 临时张量

默认回退值：**7 GB**（代码内唯一默认，`DEFAULT_RUNTIME_OVERHEAD_GB`；`ProfileLookup` 的「无匹配 profile」保守默认也复用该常量，见 `estimator/profile_lookup.py`）。

> 该值优先取 runtime profile 中的 `runtime_memory_overhead_gb`（候选生成阶段按 GPU/后端/精度/TP 查询 profile 后传入估算器）。profile 中常见取值 5.0~7.0 GB（小 GPU / SGLang 偏低、H 系列 vLLM 偏高，如三场景的推荐配置用 6.0 GB）；仅当无匹配 profile 时才回退到默认 7 GB。

### 安全余量

在小计上乘以 10%，用于应对：
- 显存碎片
- 峰值 vs 平均分配差异
- 长序列时的意外峰值

### 总公式

```
total = (模型权重 + KV Cache + 运行时开销) × 1.10
```

> 单位说明：代码内部统一以 **GiB（1024³ 字节）** 为 GB 口径（`/ 1024**3`）。文档中的数值若按十进制 GB（10⁹）换算会有约 7% 差异，以代码为准。

## 可行性判断

配置**可行**的条件：
```
total ≤ gpu_memory_gb × 0.95
```

0.95 因子为 OS/驱动预留 5% 显存。

## 参数对显存的影响

| 变更 | 显存影响 | 权衡 |
|------|----------|------|
| TP ↑ | 权重 ↓，KV ↓ | 需要更多 GPU，通信开销增加 |
| PP ↑ | 权重 ↓ | Pipeline 气泡，延迟增加 |
| FP8 精度 | 权重 ↓ 50% | ~0.5% 质量损失 |
| FP8 KV Cache | KV ↓ 50% | ~0.2% 质量损失 |
| max_num_seqs ↓ | KV ↓ | 吞吐降低 |
| 上下文长度 ↓ | KV ↓ | 无法服务长请求 |

## 局限性

- 激活内存作为运行时开销的一部分近似处理，未逐层计算
- 未建模 PagedAttention（vLLM 块级 KV 管理）的显存节省
- Prefix Cache 共享内存未显式建模
- 未考虑 Speculative Decoding 的额外显存开销
