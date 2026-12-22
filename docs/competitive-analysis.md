# 竞品调研与能力差距分析

> 调研时间：2026-12。结论基于各竞品公开文档与论文，AutoPilot 能力基于当前代码库（HEAD 1091 轮，980 tests）。

## 一、定位对比

AutoPilot 是**离线「规划 + 对账建议」工具**：plan 阶段基于模型/集群/流量/画像/SLO 穷举配置空间生成推荐方案与完整推理链；reconcile 阶段基于 telemetry 产出人工可执行的调整建议（含风险分级、冷却防震荡、信号披露），但不自动执行。

竞品普遍是**在线控制平面**：直接驱动 Kubernetes 扩缩容或网关路由。

## 二、能力对照矩阵

| 能力 | AutoPilot | NVIDIA Dynamo Planner | AIBrix | llm-d | SkyPilot Endpoints |
|---|---|---|---|---|---|
| 配置搜索（TP/PP/精度/批参数/缓存策略） | ✅ 穷举+剪枝+备选排序+无解诊断 | ✅ 基于自动画像 | ⚠️ 偏扩缩容 | ⚠️ 偏路由调度 | ⚠️ 偏部署放置 |
| 闭环调整建议（信号+守卫+披露） | ✅ 8 类信号+冷却+滞后+风险分级 | ✅ | ✅ | ✅ | ✅ |
| 自动执行调整 | ❌ 仅建议 | ✅ K8s 直接扩缩 | ✅ HPA/KEDA 适配 | ✅ 网关层 | ✅ 多集群重建 |
| Prefill/Decode 分离部署规划 | ❌ | ✅ 核心能力 | ✅ | ✅ 核心能力 | ❌ |
| 请求级 SLO 路由/准入（如 `x-slo-ttft-ms`） | ❌ | ⚠️ 部分 | ⚠️ | ✅ header 级，超预算准入即拒绝 | ❌ |
| 预测性扩缩容 | ❌ 仅反应式（trailing streak 确认） | ✅ 预测式+画像 | ✅ | ✅ | ⚠️ |
| Prometheus / Grafana 集成 | ❌ 仅 JSON/Markdown 产物 | ✅ 官方 dashboard | ✅ | ✅ | ✅ |
| 多集群 / 多区域放置与故障恢复 | ❌ | ⚠️ K8s 单平面 | ⚠️ | ❌ | ✅ 核心能力（跨集群扩缩+故障重建） |
| KV cache offload / 传输感知 | ❌ | ✅ | ✅ NIXL | ✅ | ❌ |
| 决策透明度 / 审计产物 | ✅ 最强（decision_report/log 全链路） | ⚠️ | ⚠️ | ⚠️ | ⚠️ |
| 输入过期检测（load beyond plan） | ✅ | ❌ | ❌ | ❌ | ❌ |
| 状态损坏显式披露（拒绝静默回退） | ✅ | ❌ | ❌ | ❌ | ❌ |

## 三、缺口排序（建议实现优先级）

1. **Prometheus/OpenMetrics 导出**（低成本、高运维价值）。reconcile 已产出结构化 signals/actions，新增 metrics 导出器即可接入现有监控栈；当前每轮需人工阅读 decision_log.md。
2. **预测式扩缩容**。`analyzer/workload.py` 已有 `time_pattern` 峰谷判定，但 reconcile 只做反应式 trailing-streak 判断；利用既有时间模式对下一窗口做前瞻预测，可避免「高峰来了才发现、再等 3 窗确认」的滞后。
3. **建议执行器（apply + 回滚）**。Dynamo/AIBrix 均能直接改 K8s；AutoPilot 的 actions.json 需人工执行。可先做「带回滚的半自动执行」——保留逐动作审计与 dry-run 语义（plan 已有 `--dry-run`）。
4. **Prefill/Decode 分离规划**。长生成场景（scenario_2_long_generation）下 P/D 分离已是主流方案；规划器目前只有单副本内 TP/PP 一维，缺分离拓扑维度。
5. **多集群放置**。SkyPilot 式「单份 YAML 声明 + 跨集群调度 + 故障重建」；对自有专有云场景优先级较低。

### 实施状态（全部落地）

| # | 缺口 | 落地实现 | 证据 |
|---|------|----------|------|
| 1 | Prometheus 导出 | `reporter/metrics_exporter.py`：reconcile 产出 `metrics.txt`（信号口径与决策口径一致，激活信号键与 reporter 披露键同步测试防漂移） | PR #1 前身提交 `9a13497` |
| 2 | 预测式扩容 | reconcile 决策引擎：TTFT 处于 SLO 预算 80%–100% 且队列持续增长、无活动违反时产出置信度 0.65 的低优先级 scale_up 建议（池无余卡时 `predictive_scale_up_blocked` 披露） | 提交 `7ecdf31` |
| 3 | apply + 回滚 | `reconciler/executor.py` + `autopilot apply/rollback`：先校验后写入的原子 apply、逐字节备份、apply_log.json、拒绝二次回滚；dry-run 零写入 | PR #1（`a2489e3`） |
| 4 | P/D 分离建议 | `planner/disaggregation.py`：单相主导负载 + 双池集群产出两池分配 advisory，明示 KV 传输开销未建模、不改推荐方案 | PR #2（`a800765`） |
| 5 | 多池放置 | `planner/placement.py`：池打满时溢出副本按最便宜同类池优先放置，部分吸收显式披露 shortfall，注明跨池路由未建模 | PR #3（`8f93260`） |

## 四、AutoPilot 领先项（应保持的差异化）

- **决策可解释性**：plan/reconcile 均产出全链路决策报告，含被否决备选的量化权衡说明。
- **拒绝静默回退**：YAML/JSON 重复键显式拒绝、状态文件损坏区分原因披露、非精确画像显式降置信度。
- **冷却按窗口序号计算**：telemetry 缺窗不会高估/抹平证据时长（竞品普遍按记录条数）。
- **`load_beyond_plan` 输入过期检测**：观测速率超出规划适用范围时明确告知 plan 输入已过期，而非继续按延迟信号盲调。

## 五、主要信息来源

- NVIDIA Dynamo Planner：<https://docs.dynamo.nvidia.com/dynamo/v1.1.0/components/planner>
- AIBrix Autoscaler：<https://aibrix.readthedocs.io/latest/designs/aibrix-autoscaler.html>
- llm-d 文档：<https://llm-d.ai/docs/0.7>
- SkyPilot Endpoints：<https://skypilot.ai/blog/skypilot-endpoints>
- TokenScale（arXiv 2512.03416）：<https://arxiv.org/abs/2512.03416v1>
- Scissorhands（arXiv 2501.08090）：<https://arxiv.org/abs/2501.08090>
