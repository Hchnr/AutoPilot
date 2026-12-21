# Workload 分析

## 目的

Workload 分析器将原始请求日志（`traffic.jsonl`）转化为结构化的 `WorkloadSummary`，驱动所有下游决策。目标是刻画系统需要处理的*工作类型*，从而做出合适的配置选择。

## 输入格式

`traffic.jsonl` 每行一个 JSON 对象：

```json
{
  "timestamp_ms": 1719100800000,
  "input_tokens": 3500,
  "output_tokens": 250,
  "prefix_id": "customer-service-kb-v3",
  "priority": "interactive"
}
```

## 提取特征

### Token 长度分布

计算输入和输出 Token 的 P50、P90、P99。直接影响：
- 显存规划（KV Cache 分配使用 P99）
- Chunked Prefill 决策（输入 P90 > 2048 时启用；单批预算装不下模型窗口时强制启用）
- Prefill 分块大小选择

### 请求速率（RPS）

使用 1 分钟滑动窗口计算：
- **avg_rps** = 总请求数 / 总时长
- **peak_rps** = max(窗口内请求数 / 窗口时长)
- **burst_ratio** = peak_rps / avg_rps

突发比 > 2.0 表示有显著流量尖峰，容量规划需要预留余量。

**短观测时长的窗口退化。** 若 trace 的观测时长不足 60s（例如 30s 的压测数据），
用整 60s 做分母会让窗口内请求数永远 ≤ 总请求数，`peak_rps` 必然低于 `avg_rps`
并被兜底成均值——于是**任何**短 trace 的 `burst_ratio` 都恒为 1.0，「前 10% 时间
打了 10 倍流量」与完全均匀的 trace 得到完全相同的分析结果，下游的突发余量被静默
取消。因此观测时长 < 60s 时窗口取「观测时长 / 4」（下限 1s）：均匀流量下每窗请求
数同样是总量的 1/4，`peak_rps` 仍等于 `avg_rps`，不会凭空造出突发；而 30s 内前
10% 时间的尖峰会被识别为 `burst_ratio ≈ 3.5`。观测时长 ≥ 60s 时口径不变。

**跨度不足 1 秒时 RPS 同样是假设值。** 除零跨度（所有记录同时间戳，或 trace 只有
一条记录）以外，毫秒级跨度也会让 `总请求数 / 总时长` 失去意义：跨度 1ms 的两条请求
会算出 2000 RPS，plan 会把所有组合判成「TTFT 超 SLO」，最后报「无法生成任何可行部署
方案，请加卡/换池」——真正的原因只是 trace 太短。因此 `MIN_MEASURABLE_SPAN_MS`
（1000ms）以下的跨度统一退化为「记录数 / 1 秒」，即把 N 条请求读成 N rps，并把
`WorkloadSummary.rps_span_unknown` 置为 `true`，决策报告输出
`RPS basis is assumed, not measured` 并建议用覆盖数分钟、带真实时间戳的 trace 重新
导出。这个值只是上限假设，不是测量结果：真实跨度若是 1 小时，实际均值速率可能低几个
数量级，按它推算的容量、卡数与成本都会被高估（甚至直接判无解）。

### Prefix 复用分析

两个指标共同决定 Prefix Cache 是否有益：

1. **覆盖率** = 携带 prefix 的请求数 / 总请求数
   - 有多少比例的流量能从缓存中受益？
2. **复用率** = 1 - (唯一 prefix 数 / 携带 prefix 的请求总数)
   - 在有 prefix 的请求中，同一 prefix 被复用的频率如何？

只有当**覆盖率 > 30% 且复用率 > 30%** 时才启用 Prefix Cache。这避免了两种无效场景：
- 低覆盖率：大部分请求没有 prefix，缓存收益微小
- 低复用率：每个请求用不同 prefix，缓存命中率极低

### 并发估算

使用 Little 定律：`L = λ × W`

其中：
- λ = avg_rps
- W = 估算处理时间 = output_tokens × 20ms（decode）+ input_tokens × 0.5ms（prefill）

这两个「单 token 服务时间」是**假设值**，代码里由 `ASSUMED_DECODE_MS_PER_TOKEN` /
`ASSUMED_PREFILL_MS_PER_TOKEN` 单一来源提供，报告在 `Estimated concurrency` 行旁与
`## Unverified Assumptions` 段两处声明：它并非任何一台 GPU 上的实测值。写法必须披露，
是因为它不只是展示数字——`max_num_seqs` 直接按「并发 × 1.5」推出，真实单 token 延迟
更高时，所需并发与批量都比报告值大，读者若把它当实测结论就会低估所需批量与成本。

估算结果用于设定 `max_num_seqs` 的初始值（`_decide_max_num_seqs`：并发 × 1.5，下限 16，上限按显存容量分档 64/128/256）和计算容量需求。

**同一个公式还算一份峰值并发**：`peak_concurrency = peak_rps × W`（`WorkloadSummary.peak_concurrency`）。延迟/SLO 判定用这一份，不用平均并发——SLO 是对每一个请求的承诺，峰值时刻的请求同样要满足，而容量余量本来就用 `peak_rps` 估算；两处口径不一致会让突发流量的 TTFT 被低估 `burst_ratio` 倍（实测 8.3 平均并发 / 66.1 峰值并发的 trace，旧算法把 835ms 报成 174ms）。缺省值 0 表示未知（旧产物、手工构造的 summary），消费方回退到 `estimated_concurrency`；突发时报告会把两个数字都写出来。

初始值只按显存**容量档位**粗分，真正的 KV 占用还取决于 `max_num_seqs × 上下文长度`，因此生成候选时还会按「显存实际放得下的最大值」收敛（`_fit_max_num_seqs`）：先试初始值，放不下则在 `[16, 初始值)` 上二分（显存随 `max_num_seqs` 单调不减），连 16 都放不下才判定该 `(pool, backend, precision, tp, pp, kv_dtype)` 组合不可行。缺少这一步时，高并发 + 长上下文会出现「压低并发明明能跑，却报无可行方案」的假阴性。

### 时间模式检测

将观测窗口划分为 5 分钟桶，**仅使用被 [min_ts, max_ts] 完整覆盖的桶**（避免首/末部分桶被低估为谷值），检查峰谷 RPS 差异是否超过均值的 50% **且绝对差超过 1 条记录**（低于该下限属整窗口取整的量化伪影，均匀流量不应被误报）。完整窗口不足 3 个时样本不足以判断，直接判定无时间模式。注意判据只看**完整覆盖的窗口数**，不看非空桶数：两段突发之间整段空闲（如 10:00 与 10:20 各一批、中间 3 个窗口 0 RPS）时非空桶只有 2 个，但完整窗口有 4 个且谷值确为 0，仍应判出时间模式。存在时间模式意味着系统可能受益于基于时间的扩缩策略（当前版本未实现，但会标记给运维人员）。

### 负载分类

- **Prefill 密集型**：输入/输出 Token 比 > 3.0 → 优先保证 prefill 吞吐
- **延迟敏感型**：> 50% 请求为 "interactive" 优先级 → 更严格的 TTFT/ITL 目标
- **Decode 密集型**：输出相对输入较长 → ITL 优化更重要

## 特征如何驱动决策

| 特征 | 影响 |
|------|------|
| input_tokens_p90 > 2048 | 启用 Chunked Prefill（另：单批预算装不下 `max_model_len` 时强制启用，否则 vLLM 拒绝启动） |
| prefix 覆盖率 > 30% 且复用率 > 30% | 启用 Prefix Cache |
| burst_ratio | 容量余量大小 |
| estimated_concurrency | max_num_seqs 初始值 |
| peak_concurrency | TTFT/ITL 与 SLO 判定（并发分母） |
| is_prefill_heavy | Prefill 分块大小调优 |
| is_latency_sensitive | 评分器权重调整 |
