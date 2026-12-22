"""流程编排器 - 串联 plan 和 reconcile 的完整流程."""

import json
import logging
import os
from pathlib import Path

import yaml

from autopilot.analyzer.workload import analyze_workload
from autopilot.estimator.memory import MemoryEstimator
from autopilot.estimator.profile_lookup import ProfileLookup
from autopilot.loader import (
    load_backends,
    load_cluster,
    load_deployment_plan,
    load_model_spec,
    load_profiles,
    load_slo,
    load_telemetry,
    load_traffic,
)
from autopilot.models import PlanResult, ReconcileResult
from autopilot.models.slo import (
    DEFAULT_P95_ITL_MS,
    DEFAULT_P95_TTFT_MS,
    SloConstraints,
    assumed_constraint_fields,
)
from autopilot.planner.candidate_generator import generate_candidates
from autopilot.planner.diagnostics import CandidateDiagnostics
from autopilot.planner.disaggregation import assess_disaggregation
from autopilot.planner.placement import assess_multi_pool_placement
from autopilot.planner.scorer import score_and_rank
from autopilot.reconciler.analyzer import analyze_telemetry
from autopilot.reconciler.decision_engine import (
    decide_actions,
    dedupe_same_window,
    is_error_rate_elevated,
)
from autopilot.reconciler.safeguards import SafeguardEngine
from autopilot.reconciler.state import (
    load_state,
    save_last_action_window,
    window_index,
)
from autopilot.reporter.metrics_exporter import generate_metrics
from autopilot.reporter.plan_reporter import generate_plan_report
from autopilot.reporter.reconcile_reporter import generate_reconcile_report

logger = logging.getLogger(__name__)


def _atomic_write_text(path: Path, content: str) -> None:
    """原子写入文本：先写临时文件再 replace，避免半截文件.

    写入失败（如目录只读、磁盘满）时转为 ``ValueError``，CLI 才能给出清晰错误
    而非裸 ``OSError``/``PermissionError`` traceback。

    临时文件名带上进程号：若多个 reconcile/plan 进程写同一目录，共享的固定
    ``.tmp`` 路径会让先完成的 ``replace`` 把另一进程的临时文件移走，后者随即
    报 ENOENT 写入失败；唯一文件名从根上消除这一竞态。
    """
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, path)
    except OSError as e:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            # 父路径不是目录时清理也会抛 NotADirectoryError；清理失败不得
            # 掩盖原始的写入 OSError，否则 ValueError 契约失效。
            pass
        raise ValueError(f"写入文件失败: {path}: {e}") from e


def _prepare_output_dir(output_dir: str | Path) -> Path:
    """准备输出目录，返回 Path.

    - output 指向一个已存在的文件 → mkdir 会抛 FileExistsError 并以 traceback
      崩溃；这里提前给出清晰的 ValueError（CLI 会转成友好错误）。
    - 目录不可写（只读挂载/权限不足）→ mkdir/写入抛 OSError，同样转为 ValueError，
      避免泄漏 PermissionError traceback。
    """
    output = Path(output_dir)
    if output.exists() and not output.is_dir():
        raise ValueError(f"输出路径已存在且不是目录: {output}")
    try:
        output.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise ValueError(f"无法创建输出目录: {output}: {e}") from e
    return output


def plan_workflow(
    model_path: str,
    cluster_path: str,
    backends_path: str,
    traffic_path: str,
    profiles_path: str,
    slo_path: str,
    output_dir: str | None = None,
    write_output: bool = True,
) -> PlanResult:
    """执行完整的 Plan 流程.

    Args:
        write_output: 为 False 时仅计算并返回结果，不落盘（dry-run）。
        output_dir: 落盘目录；``write_output=True`` 时必填。
    """

    # 1. 加载输入
    model = load_model_spec(model_path)
    cluster = load_cluster(cluster_path)
    backends = load_backends(backends_path)
    traffic = load_traffic(traffic_path)
    profiles = load_profiles(profiles_path)
    slo = load_slo(slo_path)

    # 2. Workload 分析
    workload = analyze_workload(traffic)

    # 3. 初始化估算器
    memory_estimator = MemoryEstimator(model=model)
    profile_lookup = ProfileLookup(profiles=profiles)

    logger.info("开始 Plan: 模型=%s, GPU 池=%d, 后端=%d",
                model.name, len(cluster.gpu_pools), len(backends.backends))

    # 4. 生成候选方案
    diagnostics = CandidateDiagnostics()
    candidates = generate_candidates(
        model=model,
        cluster=cluster,
        backends=backends,
        workload=workload,
        memory_estimator=memory_estimator,
        slo=slo,
        profile_lookup=profile_lookup,
        diagnostics=diagnostics,
    )
    logger.info("生成候选方案: %d 个", len(candidates))

    # 5. 评分排序
    ranked = score_and_rank(
        candidates=candidates,
        workload=workload,
        slo=slo,
        profile_lookup=profile_lookup,
        cluster=cluster,
        diagnostics=diagnostics,
    )

    # 6. 构造结果
    if not ranked:
        # 只报「请检查约束条件」无法指导处置：显存放不下要换池/换精度，池卡数不够要加卡，
        # SLO 不达标要放宽阈值或加副本，三者动作完全不同。
        detail = diagnostics.describe()
        message = "无法生成任何可行部署方案"
        if detail:
            message += f"：{detail}"
        if diagnostics.considered == 0:
            # 一个组合都没枚举到：空池/空后端/精度无交集/TP·PP 全不兼容。此前只会
            # 报「无法生成任何可行部署方案」，用户会去放宽 SLO 或加显存，而真实
            # 原因在输入的结构性缺口上。
            message += (
                "；候选空间为空：GPU 池 × 后端 × 精度 × TP × PP 没有任何组合可枚举，"
                "请检查模型与后端的 supported_precisions 是否有交集、"
                "后端 tp_values/pp_values 是否与模型 num_kv_heads/num_layers 兼容"
            )
        if workload.rps_span_unknown:
            # 观测跨度不足 1 秒（含所有记录同时间戳）时，速率是「记录数 / 1 秒」的
            # 假设值：50 条同刻请求会被读成 50 req/s，于是几乎所有组合都「TTFT 超
            # SLO」而无解。此时指路「补画像 / 换池 / 加卡」都是在错误前提上给建议，
            # 真正该做的是换一份跨度足够的 traffic。报告路径已声明该假设（见
            # plan_reporter），但无解时根本没有报告可读，只能写进这条报错。
            message += (
                "；注意本次 traffic 的观测跨度不足 1 秒（含所有记录同一时间戳），"
                f"请求速率只能按「记录数 / 1 秒」假设为 {workload.avg_rps:.0f} req/s，"
                "并非实测值：容量需求与 SLO 结论都可能被大幅高估，"
                "请先用跨度足够的 traffic 重跑，再判断是缺卡、缺画像还是要放宽 SLO"
            )
        if profile_lookup is not None and profile_lookup.default_hits:
            # 结论建立在保守默认画像上时，先补校准数据再谈换池/加卡：默认画像的吞吐
            # 只有实测的几分之一，据此扩容会系统性买多卡。
            message += (
                f"；其中 {profile_lookup.default_hits} 个组合没有任何可用校准画像"
                "（runtime_profiles 未匹配 gpu_type/backend/precision/tp 组合），"
                "估算回退到保守默认值，请先补齐画像再判断该换池还是加卡"
            )
        raise RuntimeError(message)

    # 画像覆盖不足时几乎每个候选组合都会降级一次，逐条打 WARNING 会把首跑日志刷成
    # 十几行同一件事；聚合成一条汇总，明细留在 DEBUG（--verbose 可查）。
    degradation = profile_lookup.degradation_warning()
    if degradation:
        logger.warning("%s", degradation)

    recommended = ranked[0]
    alternatives = ranked[1:4]  # top 2-3 备选

    # P/D 分离建议：负载单相主导且集群 >= 2 池时给出两池分配的 advisory。
    # 建议不改变推荐方案本身，只进报告与 plan 产物（KV 传输开销未建模，
    # 不能作为可执行方案——见 disaggregation.caveat）。
    advisory = assess_disaggregation(workload, cluster)

    # 多池放置建议：推荐池打满且同 GPU 类型还有别的池时，给出溢出副本放置。
    # 同样是 advisory：不改变推荐方案，只进报告与 plan 产物。
    placement = assess_multi_pool_placement(
        workload, cluster, recommended, slo.constraints.minimum_capacity_headroom
    )

    result = PlanResult(
        recommended=recommended,
        alternatives=alternatives,
        workload_summary=workload.model_dump(),
        disaggregation_advisory=(
            advisory.model_dump() if advisory is not None else None
        ),
        multi_pool_placement=placement,
        memory_details={
            "model_weight_per_gpu_gb": memory_estimator.model_weight_memory(
                precision=recommended.precision,
                tp=recommended.tensor_parallel,
                pp=recommended.pipeline_parallel,
            ),
            "kv_cache_per_token_bytes": memory_estimator.kv_cache_per_token(
                kv_dtype=recommended.kv_cache_dtype,
                tp=recommended.tensor_parallel,
                pp=recommended.pipeline_parallel,
                precision=recommended.precision,
            ),
            # 报告要能对照「型号名里的显存」与「实际用于估算的显存」：两者不一致时
            # 上面的峰值显存与余量对应的是另一块卡（见 plan_reporter 的告警）。
            "gpu_memory_gb": next(
                pool.memory_gb
                for pool in cluster.gpu_pools
                if pool.id == recommended.gpu_pool
            ),
        },
    )

    # 7. 输出
    if not write_output:
        logger.info("dry-run: 跳过落盘，仅返回计算结果")
        return result

    if output_dir is None:
        # dry-run 不落盘，因此允许省略 output_dir；一旦要写产物就必须有目标目录，
        # 否则会在 mkdir 处抛 TypeError（None 不是路径）。
        raise ValueError("非 dry-run 模式必须提供 output_dir（产物无处可写）")
    output = _prepare_output_dir(output_dir)

    # deployment_plan.yaml（附带 SLO 快照，供 reconcile 同源使用）
    plan_data = recommended.model_dump()
    # advisory 缺席时不得把 None 落盘成 null 字段（产物噪声）。
    plan_data.pop("disaggregation_advisory", None)
    plan_data.pop("multi_pool_placement", None)
    plan_data["slo_snapshot"] = slo.model_dump()
    # 快照里必须带上「哪些约束其实是内置默认」：SloConstraints 的默认值让没写的
    # 阈值与写成默认值的阈值在快照里完全一样，下游 reconcile 只能把 45ms 说成
    # 「来自 plan 快照」。上游 plan 明明已经告警「slo.yaml 未声明 P95 ITL」，
    # 信息却在交接处丢失，reconcile 又把它当成用户声明的目标去判定违反。
    # 全部声明时不写该键，产物与旧版一致。
    assumed = assumed_constraint_fields(slo)
    if assumed:
        plan_data["slo_assumed_constraints"] = assumed
    if result.disaggregation_advisory is not None:
        plan_data["disaggregation_advisory"] = result.disaggregation_advisory
    if result.multi_pool_placement is not None:
        plan_data["multi_pool_placement"] = result.multi_pool_placement
    _atomic_write_text(
        output / "deployment_plan.yaml",
        yaml.dump(plan_data, default_flow_style=False, allow_unicode=True),
    )

    # alternatives.json
    # advisory 字段缺席时不得把 null 落盘（产物噪声）。
    alt_data = []
    for a in alternatives:
        d = a.model_dump()
        d.pop("disaggregation_advisory", None)
        d.pop("multi_pool_placement", None)
        alt_data.append(d)
    _atomic_write_text(
        output / "alternatives.json",
        json.dumps(alt_data, indent=2, ensure_ascii=False),
    )

    # decision_report.md
    report = generate_plan_report(result, workload, slo, model, backends)
    _atomic_write_text(output / "decision_report.md", report)

    return result


def reconcile_workflow(
    plan_path: str,
    telemetry_path: str,
    output_dir: str,
    slo_path: str | None = None,
) -> ReconcileResult:
    """执行完整的 Reconcile 流程.

    Args:
        slo_path: 显式指定 SLO 文件；缺省时尝试从 plan 的 slo_snapshot 读取，
            再退化为内置保守默认值。
    """
    # 1. 加载输入
    current_plan = load_deployment_plan(plan_path)
    telemetry = load_telemetry(telemetry_path)
    telemetry, duplicate_windows = dedupe_same_window(telemetry)

    # SLO 阈值：显式文件 > plan 快照 > 内置默认，**逐字段**合并。
    # 曾经的实现是「有 --slo 就整体替换」：一份只写 ``p95_ttft_ms`` 的文件会让
    # 其余阈值悄悄退回内置默认（如 ITL 45ms），而 plan 快照里明明带着 35ms。
    # 于是同一份 telemetry 可能因为一个只改 TTFT 的局部覆盖，把真正的 ITL 违反
    # 判成「可接受」，且产物只写「来源：显式 --slo 文件」，看不出 ITL 是假设值。
    snapshot = _load_plan_slo_snapshot(plan_path)
    # 快照里哪些阈值当年是「slo.yaml 没写、取内置默认」：它们只是被快照原样搬运，
    # 不是用户声明的目标。旧 plan 产物没有这个键 → 空集合，退回「快照即声明」的旧口径。
    # 快照缺失/损坏时回退的是内置默认，不存在「快照沿用的默认值」；此时仍把残留的
    # slo_assumed_constraints 当快照来源会输出「沿用 plan 快照」的虚假出处。
    assumed_in_snapshot = (
        _load_plan_assumed_constraints(plan_path) if snapshot is not None else set()
    )
    inherited_from = "snapshot" if snapshot is not None else "default"
    constraints: SloConstraints | None = snapshot.constraints if snapshot else None
    slo_source = "default"
    threshold_sources: dict[str, str] = {}
    if slo_path:
        explicit = load_slo(slo_path).constraints
        overrides = {
            name: getattr(explicit, name) for name in explicit.model_fields_set
        }
        base = constraints if constraints is not None else SloConstraints()
        constraints = base.model_copy(update=overrides)
        slo_source = "explicit"
        threshold_sources = {
            name: (
                "explicit"
                if name in overrides
                else ("snapshot_assumed" if name in assumed_in_snapshot else inherited_from)
            )
            for name in type(constraints).model_fields
        }
    elif constraints is not None:
        slo_source = "snapshot"
        threshold_sources = {
            name: ("snapshot_assumed" if name in assumed_in_snapshot else "snapshot")
            for name in type(constraints).model_fields
        }
    # 既无 --slo 又无快照时约束保持 None：此时不存在任何用户声明的 SLO，
    # 不能凭空引入 minimum_capacity_headroom / maximum_gpu_count 这类默认值
    # 参与决策（会把「无卡数预算」变成「预算 16 卡」）。

    # 2. 分析 Telemetry
    analysis = analyze_telemetry(telemetry)
    # 记录阈值来源：当既无显式 --slo 又无 plan 快照时，会静默使用内置默认
    # （800/45ms）。若部署真实 SLO 更宽松（如 2000ms），会把正常窗口误判为违反
    # 并给出错误扩容建议。输出层据此显式声明「阈值来自内置默认」，供人工复核。
    analysis["slo_source"] = slo_source
    # 实际生效的阈值必须与来源一并写进产物：decision_log.md 会出现「TTFT SLO 连续
    # 3 个窗口违反」这类判定，但不写阈值就无法复核——同一份 telemetry 在快照
    # 800ms 与显式 --slo 2000ms 下结论完全相反。
    analysis["slo_thresholds"] = {
        "p95_ttft_ms": constraints.p95_ttft_ms
        if constraints
        else DEFAULT_P95_TTFT_MS,
        "p95_itl_ms": constraints.p95_itl_ms if constraints else DEFAULT_P95_ITL_MS,
    }
    # 逐字段来源：显式 --slo 只覆盖它写出来的字段，其余沿用快照/内置默认。只写
    # 总来源「显式 --slo 文件」会把继承来的假设值伪装成用户声明值，运维无从判断
    # 某个阈值到底该不该照办。
    if threshold_sources:
        analysis["slo_threshold_sources"] = threshold_sources
    # 同一窗口的重复行被合并时如实披露：会被计入「连续窗口」判断的观测变少，
    # 运维需要知道实际证据窗口数而不是原始行数。
    if duplicate_windows:
        analysis["duplicate_windows_merged"] = duplicate_windows

    # 3. 跨周期状态：回填上次操作窗口，实现 cooldown
    output = _prepare_output_dir(output_dir)

    state = load_state(output)
    last_action_window = state.last_action_window
    current_window = window_index(telemetry[-1].timestamp) if telemetry else 0
    # 状态文件存在却读不出窗口（截断/非 UTF-8/字段被改类型）：丢掉的是防震荡
    # 历史，本轮冷却期不生效，上一次刚执行的扩容可能被立刻重复。与 future_window
    # 同一口径——不能只在日志里留 WARNING，否则产物看起来像「从未有过操作」。
    if state.ignored_reason is not None:
        logger.warning(
            "跨周期状态文件无法使用（%s），本次按无历史状态处理", state.ignored_reason
        )
        analysis["state_ignored_reason"] = state.ignored_reason
        analysis["current_window"] = current_window
    # 状态文件可能被外部编辑（load 侧已容忍格式损坏）：窗口号不可能大于当前
    # 窗口（窗口序号随时间单调递增）。出现「未来窗口」说明状态已被篡改/损坏，
    # 若照单全收，(current - last) 恒为负会让冷却永不结束，且「后续周期重试」
    # 的提示成为虚假承诺。此时视为无历史状态并记录警告，与 docstring 的优雅
    # 降级承诺一致。
    if (
        telemetry
        and last_action_window is not None
        and last_action_window > current_window
    ):
        logger.warning(
            "状态文件中的 last_action_window=%d 大于当前窗口=%d，视为损坏数据并忽略",
            last_action_window,
            current_window,
        )
        # 忽略历史状态等于放弃防震荡保护：本次可能重复执行上次操作。仅在日志里
        # 留一句 WARNING（默认不显示）会让产物看起来像「从未有过操作」，必须把
        # 丢弃原因和两个窗口号写进产物，运维才能判断是否真的可以执行。
        analysis["state_ignored_reason"] = "future_window"
        analysis["state_last_action_window"] = last_action_window
        analysis["current_window"] = current_window
        last_action_window = None
    safeguard = SafeguardEngine(
        last_action_window=last_action_window,
        current_window=current_window,
    )

    # 4. 决策
    actions = decide_actions(
        plan=current_plan,
        telemetry=telemetry,
        analysis=analysis,
        constraints=constraints,
        safeguard=safeguard,
    )
    # 有触发信号但被冷却期压制：与「一切正常」是两回事，需在输出中区分，
    # 否则同一条 SLO 违反的 telemetry 第二次 reconcile 会被误报为部署健康。
    if not actions and safeguard.blocked_by_cooldown:
        analysis["cooldown_blocked"] = True
        # 被压制的建议动作一并写入摘要供报告披露：只说「有信号被压制」而不说
        # 压的是什么（扩容还是降并发、幅度多少），运维无法判断是否需要人工
        # 提前执行同样的变更。
        blocked = safeguard.blocked_action
        if blocked is not None:
            analysis["cooldown_blocked_action"] = {
                "action": blocked.action,
                "field": blocked.field,
                "from_value": blocked.from_value,
                "to_value": blocked.to_value,
                # 触发原因必须一起留下：被压制的动作是唯一写着「为什么该改」的载体，
                # 只留字段名与数字时，产物里只剩「有信号触发了一次变更」——可能是
                # OOM、KV 临界、TTFT/ITL 违反，也可能只是缩容。OOM 恰恰是没有
                # pending_* 兜底披露的那个信号（它一旦被压制，摘要里只剩一行
                # "OOM events: N"），读者因此无法判断要不要立刻人工执行同样的变更。
                "reason": blocked.reason,
                "origin": analysis.get("cooldown_blocked_origin", ""),
            }
    # 错误率异常（即使延迟/SLO 正常）：延迟指标健康不代表服务健康，37% 请求
    # 失败却被报「在可接受范围内」会误导运维。不自动产出配置操作，仅标记供
    # 输出层如实提示需人工排查（高错误率多源于应用层/上游故障）。
    # 注意：标记与是否产出动作无关——同周期给出「降并发」建议并不解决请求失败，
    # 曾经的 ``not actions`` 前置条件会让错误率信号在产出动作时整条消失。
    if is_error_rate_elevated(analysis):
        analysis["error_rate_elevated"] = True
    logger.info(
        "Reconcile 完成: 窗口=%d, 上次操作窗口=%s, 当前窗口=%d, 操作数=%d",
        len(telemetry),
        last_action_window,
        current_window,
        len(actions),
    )

    result = ReconcileResult(
        actions=actions,
        analysis_summary=analysis,
        current_plan=current_plan.model_dump(),
    )

    # 5. 输出
    actions_data = [a.model_dump() for a in actions]
    _atomic_write_text(
        output / "actions.json",
        json.dumps(actions_data, indent=2, ensure_ascii=False),
    )

    report = generate_reconcile_report(result)
    _atomic_write_text(output / "decision_log.md", report)

    # Prometheus 文本格式指标：把本轮分析摘要与动作转译给监控栈抓取
    # （file_sd / textfile collector），避免每轮对账都要人工读 Markdown。
    _atomic_write_text(
        output / "metrics.txt",
        generate_metrics(actions, analysis, current_plan.model_dump()),
    )

    # 若有操作，记录窗口序号供下个周期 cooldown 使用
    if actions and telemetry:
        save_last_action_window(output, current_window, telemetry[-1].timestamp)

    return result


def _load_plan_slo_snapshot(plan_path: str):
    """从 deployment_plan.yaml 读取 slo_snapshot（若存在）."""
    from autopilot.models import SloConfig

    with open(plan_path, encoding="utf-8-sig") as f:
        data = yaml.safe_load(f) or {}
    snapshot = data.get("slo_snapshot")
    if not snapshot:
        return None
    try:
        return SloConfig(**snapshot)
    except Exception as e:
        logger.warning("解析 plan 中的 slo_snapshot 失败，回退到内置默认阈值: %s", e)
        return None


def _load_plan_assumed_constraints(plan_path: str) -> set[str]:
    """从 deployment_plan.yaml 读取 slo_assumed_constraints（若存在）.

    该键记录 plan 阶段「slo.yaml 没写、实际取内置默认」的约束字段名。缺失即视为
    没有这类字段（旧产物：快照里的每个阈值都当成用户声明）。
    """
    with open(plan_path, encoding="utf-8-sig") as f:
        data = yaml.safe_load(f) or {}
    assumed = data.get("slo_assumed_constraints")
    if not isinstance(assumed, list):
        return set()
    return {str(name) for name in assumed}
