# AutoPilot — LLM 推理部署自动优化

[English](../README.md)

AutoPilot 根据模型规格、GPU 资源、流量记录、运行时性能数据和服务水平目标（SLO）推荐 LLM 推理部署配置，再根据运行遥测提出调整建议。

## 安装

需要 Python 3.11 或更高版本。

```bash
git clone https://github.com/Hchnr/AutoPilot.git
cd AutoPilot
python -m pip install -e .
```

## 快速开始

在仓库根目录运行以下命令。先用客服聊天示例生成部署方案，再用示例遥测数据评估该方案。

```bash
autopilot plan \
  --model examples/scenario_1_customer_service/model.yaml \
  --cluster examples/scenario_1_customer_service/cluster.yaml \
  --backends examples/scenario_1_customer_service/backends.yaml \
  --traffic examples/scenario_1_customer_service/traffic.jsonl \
  --profiles examples/scenario_1_customer_service/runtime_profiles.yaml \
  --slo examples/scenario_1_customer_service/slo.yaml \
  --output outputs/scenario_1/plan/

autopilot reconcile \
  --plan outputs/scenario_1/plan/deployment_plan.yaml \
  --telemetry examples/scenario_1_customer_service/telemetry.jsonl \
  --output outputs/scenario_1/reconcile/
```

`plan` 输出推荐配置、排序后的备选方案和决策报告。`reconcile` 记录调整建议及其依据。可以用 `apply` 更新方案文件，用 `rollback` 恢复原方案，或用 `verify` 启动本地 llama.cpp 或 vLLM 服务实测延迟。[命令行指南](cli.md) · [本地验证](local-verification.md)

## 工作原理

| 步骤 | 方法 |
| --- | --- |
| 分析负载 | 根据 token 长度分位数、请求速率和前缀复用情况估算并发量，为批处理和缓存配置提供依据。[负载分析](workload-analysis.md) |
| 检查显存 | 综合模型权重、KV 缓存、运行时开销和安全余量，估算单卡显存需求。[显存估算](memory-estimation.md) |
| 对候选方案排序 | 搜索 GPU 池、推理后端、精度和并行配置，按资源和延迟约束筛选，再按优化目标排序。[候选方案生成与评分](scoring.md) |
| 闭环调整 | 按时间窗口分析遥测数据，识别延迟超标和资源压力，再结合连续窗口确认、冷却期和容量约束提出调整建议。[闭环控制](closed-loop-control.md) |

## 已知限制

AutoPilot 目前支持仅解码器（decoder-only）架构。延迟估算依赖经过校准的运行时性能数据，P99 端到端延迟作为预估值供参考。[延迟估算](scoring.md#profile-based-latency-estimation) · [显存估算限制](memory-estimation.md#limitations) · [控制限制](closed-loop-control.md#limitations)

## 文档

- [系统架构与项目结构](architecture.md)
- [添加 GPU、模型和推理后端](extending.md)
- [测试与可运行场景](testing.md)
- [场景分析](scenario-analysis.md)与[关键设计考量](key-considerations.md)
- [周期性流量预测](seasonality.md)
- [自动扩缩容基准测试（对比 KEDA、llm-d 和 Dynamo 的参考策略）](benchmark.md)
