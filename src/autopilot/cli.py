"""AutoPilot CLI - 大模型 GPU 推理部署自动优化系统."""

import logging

import click

from autopilot import __version__
from autopilot.formatting import format_number, format_percent, format_rate
from autopilot.loader import load_cluster, load_model_spec, load_slo
from autopilot.models.slo import DEFAULT_P95_ITL_MS, DEFAULT_P95_TTFT_MS
from autopilot.orchestrator import plan_workflow, reconcile_workflow
from autopilot.reconciler import executor as _executor
from autopilot.reconciler.decision_engine import (
    CONSECUTIVE_WINDOWS_SCALE_DOWN,
    CONSECUTIVE_WINDOWS_SCALE_UP,
    ERROR_RATE_HEALTH_THRESHOLD,
    KV_CACHE_HIGH_THRESHOLD,
    has_active_memory_pressure,
)
from autopilot.reporter.plan_reporter import (
    assumed_constraints,
    confidence_level,
    scale_out_allowance,
)
from autopilot.reporter.reconcile_reporter import UNRESOLVED_SIGNAL_KEYS

#: 置信度档位 → 终端摘要里的画像来源说明（与报告 Confidence 一节同口径）
_CONFIDENCE_NOTES = {
    "exact": "精确匹配校准画像",
    "interpolated": "画像由同卡实测档位插值/外推得到",
    "scaled": "画像来自其他 GPU 类型的实测值按保守系数缩放",
    "default": "无可用校准画像，估算基于保守默认值",
}

# reconcile 阈值来源的中文说明（与 analysis_summary.slo_source 取值对应）
_SLO_SOURCE_TEXT = {
    "explicit": "显式 --slo 文件",
    "snapshot": "plan 快照（deployment_plan.yaml）",
    "default": "内置默认阈值",
}

#: 逐字段来源里需要单独说明的阈值 → 展示名
_THRESHOLD_LABELS = {"p95_ttft_ms": "p95 TTFT", "p95_itl_ms": "p95 ITL"}

#: 逐字段阈值来源的中文短语（接在「沿用…的 45ms」里）
_THRESHOLD_ORIGIN_TEXT = {
    "explicit": "本次 --slo 文件",
    "snapshot": "plan 快照",
    "snapshot_assumed": "plan 快照",
    "default": "内置默认阈值",
}

#: 「无人声明、只是内置默认」的来源说明（接在「= 45ms（…）」里）
_THRESHOLD_ASSUMED_TEXT = {
    "snapshot_assumed": "快照沿用的内置默认值，slo.yaml 从未声明",
    "default": "内置默认值，从未声明",
}

#: 「其实是内置默认」的来源取值：据此判定的违反可能根本不成立
_ASSERTED_THRESHOLD_ORIGINS = ("snapshot_assumed", "default")

#: reconcile_state.json 读不出窗口时的中文说明（取值见 reconciler/state.py）
_STATE_IGNORED_TEXT = {
    "unreadable": "文件不是合法的 UTF-8 JSON，可能被截断或按其他编码写回",
    "duplicate_key": "JSON 中存在重复键（解析时会静默取最后一个值，无法确定哪个是真实记录）",
    "not_a_dict": "JSON 顶层不是对象",
    "missing_field": "缺少 last_action_window 字段",
    "invalid_window": "last_action_window 不是整数",
}


def _inherited_threshold_note(summary: dict) -> tuple[str, bool] | None:
    """从快照/内置默认继承（而非用户声明）的阈值说明.

    两种情形都要解释：
    - 显式 --slo 只覆盖文件里真正写出的字段，其余沿用 plan 快照（无快照则内置默认）。
      只在终端写「来源：显式 --slo 文件」会把继承来的值说成用户声明的值：一份只改
      TTFT 的文件会让 ITL 沿用快照 35ms，运维却以为 35ms 也是这次文件指定的；
    - plan 快照里的某个阈值可能本身就是内置默认（plan 阶段已告警「slo.yaml 未声明
      P95 ITL」）。此时终端只写「来源：plan 快照」等于把假设值当成用户声明的目标。

    Returns:
        (说明文本, 是否为「无人声明过」的内置默认) —— 来自内置默认时判定依据可能
        根本不成立，需要按告警而不是提示输出。
    """
    sources = summary.get("slo_threshold_sources") or {}
    thresholds = summary.get("slo_thresholds") or {}
    explicit = summary.get("slo_source") == "explicit"
    if not explicit and summary.get("slo_source") != "snapshot":
        return None
    inherited = []
    for key, label in _THRESHOLD_LABELS.items():
        origin = sources.get(key)
        value = thresholds.get(key)
        if origin is None or origin == "explicit" or value is None:
            continue
        # 用户确实声明过（只是这次没写进 --slo）的阈值没有歧义，只在 --slo 语境下
        # 解释继承关系即可；「其实是内置默认」的才必须点名。
        if origin == "snapshot" and not explicit:
            continue
        inherited.append((label, str(origin), value))
    if not inherited:
        return None
    if explicit:
        parts = [
            (
                f"{label}（沿用 {_THRESHOLD_ORIGIN_TEXT[origin]}的 {value:g}ms）"
                if origin == "snapshot"
                else f"{label} = {value:g}ms（{_THRESHOLD_ASSUMED_TEXT.get(origin, '未知来源')}）"
            )
            for label, origin, value in inherited
        ]
        if any(origin in _ASSERTED_THRESHOLD_ORIGINS for _, origin, _ in inherited):
            # 继承来的值连 slo.yaml 都没写过：不是「想覆盖就写进 --slo」这么轻，
            # plan 阶段本身就是按内置默认值选型的。
            tail = (
                "：判定用的是上述阈值，都不是本次文件声明的，"
                "标为内置默认的更是从未被声明过，请先补全 slo.yaml 再重跑 plan"
            )
        else:
            tail = (
                "：判定用的是上述继承阈值，并非本次文件声明，如需覆盖请在 --slo 中显式写出"
            )
        note = "--slo 文件未写出 " + "、".join(parts) + tail
    else:
        # 快照里的值本身就是内置默认，写成「沿用 plan 快照的 45ms」会再套一层
        # 「的」，也不足以说明「没人声明过」，这里直接把取值和出处并列。
        parts = [
            f"{label} = {value:g}ms（{_THRESHOLD_ASSUMED_TEXT.get(origin, '未知来源')}）"
            for label, origin, value in inherited
        ]
        note = (
            "plan 快照里的 " + "、".join(parts) + "：这些阈值从未被声明过，"
            "plan 阶段就是按内置默认值选型，违反判定也可能不成立，请补全 slo.yaml 后重跑"
        )
    assumed = any(
        origin in _ASSERTED_THRESHOLD_ORIGINS for _, origin, _ in inherited
    )
    return note, assumed


def _confidence_note(confidence: float) -> str:
    """把置信度转成一句可执行的说明.

    非精确匹配时追加验证建议：终端只显示 score 时，1.0 与 0.3 看起来同样权威，
    而后者意味着延迟/容量估算可能差数倍，直接按它下单容易买错卡数。
    """
    level = confidence_level(confidence)
    note = _CONFIDENCE_NOTES[level]
    if level != "exact":
        note += "；估算依据见决策报告 Confidence 一节，上线前请在目标卡压测验证"
    return note


@click.group()
@click.version_option(version=__version__, prog_name="autopilot")
@click.option(
    "-v",
    "--verbose",
    count=True,
    help="增加日志详细程度（-v: INFO, -vv: DEBUG）",
)
def main(verbose: int):
    """AutoPilot: 大模型 GPU 推理部署自动优化系统."""
    level = logging.WARNING
    if verbose == 1:
        level = logging.INFO
    elif verbose >= 2:
        level = logging.DEBUG
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


@main.command()
@click.option(
    "--model", required=True, type=click.Path(exists=True), help="模型 spec YAML"
)
@click.option(
    "--cluster", required=True, type=click.Path(exists=True), help="集群配置 YAML"
)
@click.option(
    "--backends", required=True, type=click.Path(exists=True), help="推理后端配置 YAML"
)
@click.option(
    "--traffic", required=True, type=click.Path(exists=True), help="流量数据 JSONL"
)
@click.option(
    "--profiles", required=True, type=click.Path(exists=True), help="运行画像 YAML"
)
@click.option(
    "--slo", required=True, type=click.Path(exists=True), help="SLO 约束 YAML"
)
@click.option(
    "--output",
    required=False,
    default=None,
    type=click.Path(),
    help="输出目录（仅 --dry-run 时可省略，因为不会写入任何文件）",
)
@click.option(
    "--dry-run",
    is_flag=True,
    default=False,
    help="仅计算并打印推荐方案，不写入任何输出文件",
)
def plan(model, cluster, backends, traffic, profiles, slo, output, dry_run):
    """生成最优推理部署方案."""
    # dry-run 不落盘，却仍强制 --output：想先看一眼推荐方案也得先编一个输出目录，
    # 与「不写入任何文件」的说明矛盾，也让人以为该路径会被创建。
    if not dry_run and output is None:
        raise click.UsageError(
            "缺少 --output：plan 会把 deployment_plan.yaml 等产物写入该目录；"
            "只想查看推荐方案请改用 --dry-run"
        )
    try:
        result = plan_workflow(
            model_path=model,
            cluster_path=cluster,
            backends_path=backends,
            traffic_path=traffic,
            profiles_path=profiles,
            slo_path=slo,
            output_dir=output,
            write_output=not dry_run,
        )
    except (RuntimeError, ValueError) as e:
        # 无可行方案/输入非法时给出清晰错误，而非 traceback
        raise click.ClickException(str(e)) from e
    rec = result.recommended
    click.echo(
        f"推荐方案: {rec.gpu_pool}/{rec.backend} TP={rec.tensor_parallel} "
        f"PP={rec.pipeline_parallel} precision={rec.precision} "
        f"replicas={rec.replicas} (score={rec.score:.3f})"
    )
    # 置信度此前只写进 decision_report.md：终端摘要只给 score，精确匹配（1.0）与
    # 保守默认（0.3）看起来同样权威，而后者意味着延迟/容量估算可能差数倍。
    click.echo(f"推荐方案置信度: {rec.confidence:.2f}（{_confidence_note(rec.confidence)}）")
    # 置信度只描述「这一次画像查询有多准」，而 profile 的键是 (gpu, backend,
    # precision, tp)——没有流水线维度。PP>1 时上面那行 1.00 指的是「TP=4 的单段
    # 画像精确匹配」，TTFT/ITL 与容量余量却都不含流水线 bubble（最坏 (PP-1)/PP 的
    # 效率损失）。报告里有这条 ⚠️，终端只写置信度 1.00，读者会把「精确匹配」理解成
    # 「这个拓扑被测过」，据此直接按容量余量定副本数。实测把 scenario_1 的 GPU 单价
    # 置 0 后推荐就翻到 TP=4 PP=2，终端当时一个字都没提 PP 未实测。
    if rec.pipeline_parallel > 1:
        bubbles = (rec.pipeline_parallel - 1) / rec.pipeline_parallel
        click.echo(
            f"⚠️ 推荐方案的 PP={rec.pipeline_parallel} 从未被实测：runtime_profiles 的键是"
            f"(GPU, backend, precision, TP={rec.tensor_parallel})，没有流水线维度，"
            "上面的置信度只覆盖单段画像；TTFT / ITL 与容量余量都不含流水线 bubble"
            f"（最坏约 {format_percent(bubbles)} 效率损失，micro-batch 多时远小于此），容量余量是"
            "上界——按它定副本数之前请在目标部署上实测每 token 延迟与吞吐"
        )
    # slo.yaml 未声明的约束会取内置默认值，且直接参与候选淘汰：不提示的话，终端
    # 摘要与报告都读起来像「方案已满足你声明的 SLO」，而真实 SLO 可能差一个量级。
    slo_config = load_slo(slo)
    assumed = assumed_constraints(slo_config)
    if assumed:
        click.echo(
            "⚠️ slo.yaml 未声明 " + "、".join(assumed)
            + "：候选按这些内置默认值过滤，与实际 SLO 不符时请补全后重跑"
        )
    # 观测跨度不足 1 秒（含所有记录同时间戳）时，速率是「记录数 / 1 秒」的假设值：
    # 60 条同刻请求会被读成 60 req/s，据此得出的副本数与容量都会偏大。这条假设
    # 此前只写在 decision_report.md 里，而终端摘要通常才是被真正读到的部分——只看
    # score 与置信度会以为推荐配置是按实测吞吐算出来的。
    workload = result.workload_summary
    if workload.get("rps_span_unknown"):
        click.echo(
            "⚠️ 本次 traffic 的观测跨度不足 1 秒（含所有记录同一时间戳）：请求速率只能"
            f"按「记录数 / 1 秒」假设为均值 {workload.get('avg_rps', 0):.0f} / 峰值 "
            f"{workload.get('peak_rps', 0):.0f} req/s，并非实测值，推荐的副本数与容量"
            "可能因此偏大；请用跨度足够的 traffic 复核后再采购"
        )
    # 候选把 KV 的上下文长度取 min(P99 输入 + P99 输出, max_model_len)：超出窗口的
    # 请求在后端会被截断或直接拒绝，方案的延迟/吞吐/显存只对「装得下」的那部分流量
    # 成立。报告里有这条 ⚠️，但终端摘要此前照样打印 score 与置信度，读起来像「这个
    # 方案只能服务一半的流量」这件事不存在——它比任何 SLO 超出都更根本。
    model_spec = load_model_spec(model)
    p99_context = float(workload.get("input_tokens_p99") or 0.0) + float(
        workload.get("output_tokens_p99") or 0.0
    )
    if p99_context > model_spec.max_model_len:
        click.echo(
            f"⚠️ 本次 trace 的 P99 输入 + P99 输出 = {format_number(p99_context)} token 已超过 "
            f"max_model_len={model_spec.max_model_len}：超出窗口的请求在后端会被截断或"
            "直接拒绝，推荐的延迟 / 吞吐 / 显存只对装得下的那部分流量成立（KV 按 "
            "max_model_len 封顶算）；上线前请先量超长请求占比，或提高 max_model_len"
        )
    # 显存余量按「P99 输入 + P99 输出」封顶后的上下文算，不是最坏情况上界：示例
    # scenario_1 的 5465 token/序列 对应 max_model_len 32768，接近窗口的请求单序列
    # KV 是假设值的 6 倍。终端既不打印余量，也不提这层口径，读者只看到 score 与
    # 置信度，就会以为「余量 78% 很安全」，而几条并发的长上下文请求足以把它吃光并
    # OOM——reconcile 侧把 OOM 当第一优先级信号，规划侧却把它藏起来。
    sizing_context = rec.kv_sizing_context_tokens
    if sizing_context is not None and sizing_context < model_spec.max_model_len:
        kv_ratio = model_spec.max_model_len / sizing_context
        click.echo(
            f"⚠️ 显存余量 {format_percent(rec.estimated_memory_headroom)} 不是最坏情况上界：它按 "
            f"{sizing_context} token/序列 估算，而模型可接收 {model_spec.max_model_len} "
            f"token，接近窗口的请求单序列 KV 约为假设值的 "
            f"{format_number(kv_ratio, reference=1.0)} 倍，几条并发的"
            "长上下文请求就能吃光余量并 OOM；长上下文占比不低时请按它重定 KV 池，或"
            "限制可服务的上下文长度"
        )

    # cluster.yaml 的 hourly_cost_per_gpu 填 0（on-prem、还没询价）时，成本列、
    # 「月成本 $0」与 minimize_hourly_cost 目标一起退化成常数：所有候选成本分相同，
    # 排名实际只由延迟 / 吞吐 / 质量决定，「最省钱」无从谈起。实测把 scenario_1 两个
    # 池的单价置 0 后，推荐方案从 TP=4 PP=1（score=0.840）翻成 PP=2（0.895）——一个
    # 连单段画像都没有的流水线配置上了榜首，而终端与报告都只写「$0.00 / 小时、月 $0」。
    cluster_spec = load_cluster(cluster)
    prices = {pool.id: pool.hourly_cost_per_gpu for pool in cluster_spec.gpu_pools}
    if prices.get(rec.gpu_pool, 0.0) == 0:
        scope = (
            "cluster.yaml 里所有 GPU 池的 hourly_cost_per_gpu 都是 0"
            if all(price == 0 for price in prices.values())
            else f"推荐池 {rec.gpu_pool} 的 hourly_cost_per_gpu 是 0"
        )
        click.echo(
            f"⚠️ {scope}：成本列与「月成本 $0」不是「免费」，而是「没有价格」——"
            "minimize_hourly_cost 目标在所有候选上退化为同一个常数，排名实际只由"
            "延迟 / 吞吐 / 质量决定，「最省钱」的结论不成立（内置场景实测：单价置 0 "
            "后推荐方案直接换成另一个配置）；请填真实单价后重跑，再拿成本做采购依据"
        )

    # memory_gb 与 gpu_type 名字里的显存不一致时，估算同时用了「两块不同的卡」：
    # 显存可行性、max_num_seqs 上界与余量按 memory_gb 算，吞吐 / 延迟画像按
    # gpu_type 查。复制一个池再改其中一个字段（把 gpu_type 改成 L40S-48GB 却留着
    # H800 的 memory_gb: 80）是最常见的写法，结果是按 80GB 判「装得下」的方案被
    # 部署到 48GB 卡上，启动即 OOM，而终端与报告都只字未提。
    for pool in cluster_spec.gpu_pools:
        if not pool.memory_gb_conflicts_with_type:
            continue
        click.echo(
            f"⚠️ GPU 池 {pool.id} 的 memory_gb={pool.memory_gb:g} 与型号名 "
            f"{pool.gpu_type} 里的 {pool.memory_gb_in_type:g}GB 不一致：显存可行性、"
            "max_num_seqs 与显存余量都按 memory_gb 计算，而吞吐 / 延迟画像按 gpu_type "
            "查表——两者不是同一张卡时，上面的「装得下」与余量对应的是另一块卡；"
            "请确认 memory_gb 是这块卡的真实显存，改完重跑"
        )

    # 关闭 chunked prefill 时，一次前向必须装下整条 prompt：max_num_batched_tokens
    # 就是单条请求能用的上下文上限，而不是 max_model_len。scenario_2（长生成场景）
    # 曾经挑出 max_num_batched_tokens=6104 / max_model_len=32768 / chunked prefill
    # 关闭的组合——vLLM 在该组合下直接拒绝启动，摘要只好反过来劝读者自己改配置。
    # 现在由候选生成端保证自洽（预算装不下模型窗口就打开 chunked prefill，见
    # `generate_candidates`），这里不再需要一条「请自行修方案」的告警：
    # 方案本身要么能起来，要么不会出现在推荐里。

    # p99_e2e_ms 声明了却不参与候选过滤：三个内置场景的推算值分别是 8.2s / 64s /
    # 48s，对应声明的 8s / 30s / 15s 全部超出（scenario_2 超两倍），而终端摘要只给
    # score 与置信度，读起来像「三条 SLO 都达标」。报告里有一条 ⚠️，但摘要才是最常
    # 被读到的那一份，必须同样点名，并说清补救方向（压单 token 时间，而不是加卡）。
    p99_output_tokens = float(workload.get("output_tokens_p99") or 0.0)
    e2e_p99_ms = rec.estimated_p95_ttft_ms + rec.estimated_p95_itl_ms * max(
        p99_output_tokens - 1.0, 0.0
    )
    if (
        "p99_e2e_ms" in slo_config.constraints.model_fields_set
        and e2e_p99_ms > slo_config.constraints.p99_e2e_ms
    ):
        # 「加副本」要看额度：本方案 replicas × TP × PP 已经等于池容量或
        # maximum_gpu_count 时，加副本根本无从执行——摘要上方的
        # 「总计 X 卡 / 池容量 Y 卡」与这句「加副本」会互相打脸。
        spare, limit_name = scale_out_allowance(rec, slo_config)
        if spare >= rec.tensor_parallel * rec.pipeline_parallel:
            remedy = "要压它得降单 token 时间（加副本或换更快的池）"
        else:
            # 英文口径在报告里是 "the GPU pool's capacity" / "maximum_gpu_count"
            limit_label = "池容量" if limit_name == "the GPU pool's capacity" else limit_name
            remedy = (
                "要压它得降单 token 时间，但加副本需要再 "
                f"{rec.tensor_parallel * rec.pipeline_parallel} 张卡，"
                f"{limit_label}只剩 {spare} 张：请先扩池/抬高额度，"
                "或当天直接换更快的池"
            )
        click.echo(
            f"⚠️ 推算 P99 端到端 {format_number(e2e_p99_ms, reference=slo_config.constraints.p99_e2e_ms)}ms 已超过 slo.yaml 声明的 "
            f"p99_e2e_ms={slo_config.constraints.p99_e2e_ms:g}ms（P95 TTFT + P95 ITL × "
            f"(P99 输出 {format_number(p99_output_tokens)} token − 1)）：推荐方案只按 P95 TTFT / "
            f"P95 ITL 过滤，这条预算没参与筛选；{remedy}，或确认该预算本就不该生效并调大它"
        )
    if dry_run:
        click.echo("dry-run: 未写入任何文件")
    else:
        click.echo(f"输出目录: {output}")


@main.command()
@click.option(
    "--plan",
    "plan_path",
    required=True,
    type=click.Path(exists=True),
    help="当前部署方案",
)
@click.option(
    "--telemetry", required=True, type=click.Path(exists=True), help="线上指标 JSONL"
)
@click.option(
    "--slo",
    "slo_path",
    required=False,
    default=None,
    type=click.Path(exists=True),
    help="SLO 约束 YAML（缺省时从 plan 的 slo_snapshot 读取）",
)
@click.option("--output", required=True, type=click.Path(), help="输出目录")
def reconcile(plan_path, telemetry, slo_path, output):
    """基于线上指标进行闭环调整."""
    try:
        result = reconcile_workflow(
            plan_path=plan_path,
            telemetry_path=telemetry,
            output_dir=output,
            slo_path=slo_path,
        )
    except (RuntimeError, ValueError) as e:
        # 输入非法（如 plan 字段缺失/越界）时给出清晰错误，而非 traceback
        raise click.ClickException(str(e)) from e
    # 阈值来源为内置默认时显式告警：此时「违反」判定基于假设的 800/45ms，
    # 若部署真实 SLO 更宽松，建议可能是错的，需人工复核后再执行。
    # 阈值来源与生效阈值都必须在终端可见：摘要里的「违反 SLO」判定若不带阈值，
    # 运维无法判断这次结论是按快照、按 --slo 还是按内置默认得出的。
    thresholds = result.analysis_summary.get("slo_thresholds") or {}
    if thresholds:
        source_text = _SLO_SOURCE_TEXT.get(
            str(result.analysis_summary.get("slo_source")), "未知"
        )
        click.echo(
            f"阈值: p95 TTFT ≤ {thresholds['p95_ttft_ms']:g}ms / "
            f"p95 ITL ≤ {thresholds['p95_itl_ms']:g}ms（来源：{source_text}）"
        )
    if result.analysis_summary.get("slo_source") == "default":
        click.echo(
            "⚠️ 未找到 --slo 文件或 plan 快照：本次使用内置默认阈值"
            f"（TTFT {DEFAULT_P95_TTFT_MS:g}ms / ITL {DEFAULT_P95_ITL_MS:g}ms）。"
            "以下判定基于假设阈值，请核对实际 SLO。"
        )
    inherited_note = _inherited_threshold_note(result.analysis_summary)
    if inherited_note:
        note, assumed = inherited_note
        click.echo(f"{'⚠️ ' if assumed else '提示：'}{note}。")
    # 同一 5 分钟窗口的重复记录会被合并（连续窗口确认按窗口计数）：必须显式告知，
    # 否则原始行数与实际参与判定的窗口数不一致，运维会误以为证据窗口更多。
    merged_windows = result.analysis_summary.get("duplicate_windows_merged", 0)
    if merged_windows:
        click.echo(
            f"⚠️ 合并了 {merged_windows} 条与同窗口更新记录重复的 telemetry："
            "每个 5 分钟窗口仅按最新一条计入「连续窗口」，避免一次观测被误当成多个窗口。"
        )
    # 状态文件的上次操作窗口在未来（时钟回拨/telemetry 回放）：历史冷却被丢弃，
    # 本次可能重复执行上次操作，必须显式说明，而不是只在日志里留 WARNING。
    if result.analysis_summary.get("state_ignored_reason") == "future_window":
        click.echo(
            "⚠️ 跨周期状态文件记录的上次操作窗口"
            f"（{result.analysis_summary.get('state_last_action_window')}）晚于当前观测窗口"
            f"（{result.analysis_summary.get('current_window')}）：已忽略该历史状态，"
            "本次冷却期不生效，可能与上次操作重复——请核对时钟与 telemetry 顺序。"
        )
    elif result.analysis_summary.get("state_ignored_reason"):
        # 状态文件存在却读不出窗口：与「首次运行无状态文件」是两回事，冷却历史
        # 丢了但产物原本看起来一切正常，运维会以为没有上次操作。
        reason = str(result.analysis_summary.get("state_ignored_reason"))
        detail = _STATE_IGNORED_TEXT.get(reason, f"未知原因（{reason}）")
        click.echo(
            f"⚠️ 跨周期状态文件 reconcile_state.json 无法使用（{detail}）："
            "上次操作窗口未知，本次冷却期不生效，可能与上次操作重复——"
            "执行前请确认最近一次变更，并删除该文件后重新积累历史。"
        )
    summary = result.analysis_summary
    if result.actions:
        for action in result.actions:
            # change_gpu_pool 的目标池需人工选定，to_value 为空，避免打印成 "-> "
            if action.to_value == "" and action.from_value != "":
                change = f"{action.from_value} -> (需人工指定目标池)"
            else:
                change = f"{action.from_value} -> {action.to_value}"
            # 中/高风险操作 requires_restart=true：终端摘要必须点明「需重启」，
            # 否则运维只看到 risk=medium/high，容易误当在线热更新直接执行
            # （decision_log.md 已有该标记，两处口径需一致）。
            restart = "，需重启" if action.requires_restart else ""
            click.echo(
                f"建议操作: {action.action} {action.field} "
                f"{change} "
                f"(risk={action.risk_level}, confidence={action.confidence:.2f}{restart})"
            )
        # 产出动作不代表其他异常消失（错误率 37% 时给出降并发建议，动作并不解决
        # 请求失败），这些提示必须与动作同时输出。
        _echo_unresolved_signals(summary, has_actions=True)
    else:
        # 区分「无数据」「被冷却期压制」「错误率异常」「有信号但无自动手段」
        # 「数据正常」多种情况：零 telemetry 时声称部署在可接受范围内是从零证据
        # 得出的结论；有触发信号但被 cooldown 压制、或信号因配置已达边界而无法
        # 自动执行时同理，都不是「健康」的证据。
        if summary.get("status") == "no_data":
            click.echo("无可用 telemetry 数据：无法判断是否需要调整。")
        elif not _echo_unresolved_signals(summary, has_actions=False):
            click.echo("无需调整：当前部署在可接受范围内。")
    click.echo(f"输出目录: {output}")


@main.command()
@click.option(
    "--plan",
    "plan_path",
    required=True,
    type=click.Path(exists=True),
    help="部署方案 YAML（apply 会原地改写该文件）",
)
@click.option(
    "--actions",
    "actions_path",
    required=True,
    type=click.Path(exists=True),
    help="reconcile 产出的 actions.json",
)
@click.option("--output", required=True, type=click.Path(), help="apply 备份与日志目录")
@click.option(
    "--dry-run",
    is_flag=True,
    default=False,
    help="只打印将要做的变更，不写任何文件",
)
def apply(plan_path, actions_path, output, dry_run):
    """把 reconcile 建议动作写回 deployment_plan.yaml（含备份与回滚日志）."""
    try:
        _executor.apply_actions(
            plan_path=plan_path,
            actions_path=actions_path,
            output_dir=output,
            dry_run=dry_run,
        )
    except _executor.ApplyError as e:
        raise click.ClickException(str(e)) from e
    if dry_run:
        return
    click.echo(f"applied to {plan_path}")


@main.command()
@click.option("--output", required=True, type=click.Path(exists=True), help="apply 的输出目录")
def rollback(output):
    """回滚上一次 apply：从备份恢复 deployment_plan.yaml."""
    try:
        restored = _executor.rollback(output)
    except _executor.ApplyError as e:
        raise click.ClickException(str(e)) from e
    click.echo(f"restored: {restored}")


def _has_unresolved_non_error_signal(summary: dict) -> bool:
    """除错误率外，是否还存在未解决的延迟 / 容量类信号.

    与 ``reconcile_reporter._has_unresolved_non_error_signal`` 口径必须一致：
    「延迟指标正常」是一句前提判断，只有其他信号都不成立时才为真。
    键集从 reporter 导入共享常量，避免两份清单漏同步。
    """
    return bool(any(summary.get(k) for k in UNRESOLVED_SIGNAL_KEYS))


def _echo_unresolved_signals(summary: dict, has_actions: bool) -> bool:
    """输出与「是否产出动作」无关的异常信号，返回是否输出了任何提示.

    这些提示彼此独立、可以同时成立，必须全部输出：此前用 ``elif`` 串联，
    错误率偏高会把「KV 已 92% 但无自动缓解手段」的容量风险整条吞掉。
    它们也不能被同周期的动作掩盖——动作只针对延迟/SLO 信号。
    """
    noticed = False
    if summary.get("cooldown_blocked"):
        # 与 decision_log 的披露口径一致：写明被压制的建议是什么，运维才能
        # 判断是否需要人工提前执行同样的变更。
        blocked = summary.get("cooldown_blocked_action")
        detail = ""
        if isinstance(blocked, dict) and blocked.get("action"):
            # change_gpu_pool 的目标池留空待人工选定，直接拼 to_value 会显示
            # 成 "-> " 空箭头，与主路径口径一致补「需人工指定目标池」。
            if blocked.get("to_value") == "" and blocked.get("from_value") != "":
                detail = (
                    f"（被压制建议：{blocked['action']}，"
                    f"{blocked.get('field')} {blocked.get('from_value')} -> "
                    "（需人工指定目标池））"
                )
            else:
                detail = (
                    f"（被压制建议：{blocked['action']}，"
                    f"{blocked.get('field')} {blocked.get('from_value')} -> "
                    f"{blocked.get('to_value')}）"
                )
            # 触发原因与 decision_log 同口径写出：OOM 没有 pending_* 兜底披露，
            # 只说「有信号被压制」时，运维看不出压的是 OOM 还是普通缩容。
            if blocked.get("reason"):
                detail += f"（触发原因：{blocked['reason']}）"
        click.echo(
            "检测到需调整的信号，但处于上次操作的冷却期内：本次不操作，"
            f"后续周期重试。{detail}"
        )
        noticed = True
    if summary.get("error_rate_elevated"):
        err = summary.get("errors", {}).get("avg_error_rate", 0)
        if has_actions:
            click.echo(
                f"⚠️ 错误率偏高（均值 {format_percent(err, reference=ERROR_RATE_HEALTH_THRESHOLD)}）：本次动作只针对触发的配置/SLO 信号，"
                "并不解决请求失败，请排查应用层/上游故障。"
            )
        elif _has_unresolved_non_error_signal(summary):
            # 同周期还有延迟/容量信号（冷却期压制、未达阈值的违反、无自动手段的
            # 容量风险）：此时不能断言「延迟指标正常」，否则与紧接着的
            # 「已连续 N 个窗口违反 TTFT」自相矛盾。
            click.echo(
                f"⚠️ 错误率偏高（均值 {format_percent(err, reference=ERROR_RATE_HEALTH_THRESHOLD)}）：延迟/容量信号也未全部解决，"
                "本次无自动配置操作建议，请排查应用层/上游故障。"
            )
        else:
            click.echo(
                "延迟指标正常，但错误率偏高：无自动配置操作建议，请排查应用层/上游故障。"
            )
        noticed = True
    historical_oom = summary.get("oom_historical")
    if historical_oom:
        # 全程累计 OOM 曾让十几窗前的一次 OOM 触发换池（需重启）；只去掉动作而不
        # 披露，则「OOM events: 2」与「在可接受范围内」同屏。两者都误导。
        click.echo(
            f"⚠️ 本批窗口内曾发生 OOM（共 {historical_oom.get('total_events', 0)} 次，"
            f"最近一次在 {historical_oom.get('windows_since_last_oom', 0)} 个窗口前），"
            f"但最近 {historical_oom.get('recent_window_count', 0)} 个窗口没有 OOM："
            "本次不据此改配置（换池需重启，近期已无 OOM），"
            "但这几次 OOM 也未被当前窗口解释——请确认触发原因"
            "（突发流量 / 批大小 / cache 增长）是否真的已解决，再认为部署健康。"
        )
        noticed = True
    rising_error = summary.get("error_rate_rising")
    if rising_error:
        # 均值把「此刻正在失败」平均掉了：20 个窗口里最新一个 60% 失败、其余干净
        # 时均值 3%，低于 5% 阈值，终端此前只打「无需调整：当前部署在可接受范围内」。
        click.echo(
            f"⚠️ 最近窗口错误率 {format_percent(rising_error.get('latest_error_rate', 0), reference=rising_error.get('threshold', 0))} 已超过 "
            f"{format_percent(rising_error.get('threshold', 0))} 健康阈值，但 "
            f"{rising_error.get('windows', 0)} 个窗口均值仅 "
            f"{format_percent(rising_error.get('avg_error_rate', 0), reference=rising_error.get('threshold', 0))}"
            f"（共 {rising_error.get('windows', 0)} 个窗口，截至最新已连续 "
            f"{rising_error.get('windows_above', 0)} 个窗口越线）：历史干净窗口"
            "把正在发生的故障平均掉了，不能据此认为部署健康——请先排查最新窗口的"
            "上游/应用日志。"
        )
        noticed = True
    if summary.get("kv_high_unactionable"):
        kv_avg = summary.get("kv_cache_utilization", {}).get("avg", 0)
        # 「扩容」要先看池里还剩几张卡：plan 正好占满池容量时，摘要上方的
        # 「池容量 N 卡」与「人工评估扩容」互相矛盾——再开一个副本要 TP × PP 张
        # 卡，池里一张都没有。
        footprint = summary.get("gpu_footprint") or {}
        spare = footprint.get("spare")
        per_replica = footprint.get("gpus_per_replica")
        if spare is None or per_replica is None:
            remedy = "必要时人工评估扩容或更换更大显存的 GPU 池。"
        elif spare >= per_replica:
            remedy = (
                f"池里还空着 {spare} 张卡，再开一个副本需要 {per_replica} 张，"
                "扩容或换更大显存的池都可以。"
            )
        else:
            remedy = (
                f"扩容当前不可行：本部署已占满池内 "
                f"{footprint.get('capacity', 0)} 张卡中的 "
                f"{footprint.get('used', 0)} 张，再开一个副本还要 "
                f"{per_replica} 张——当天能做的只有换更大显存的池（或先扩池）。"
            )
        click.echo(
            f"⚠️ KV cache 利用率持续偏高（均值 {format_percent(kv_avg, reference=KV_CACHE_HIGH_THRESHOLD)}），但生效的 KV dtype "
            f"已是最低占用，无自动可执行的缓解手段：请关注容量风险，{remedy}"
        )
        noticed = True
    quality_blocked = summary.get("kv_dtype_quality_blocked")
    if quality_blocked:
        # plan 侧被质量约束淘汰的 fp8，reconcile 同样不切：披露被拦下的事实，
        # 否则 KV 偏高却无任何提示，会被误读为部署健康。
        click.echo(
            f"⚠️ KV cache 利用率持续偏高，但切 fp8 被 slo.yaml 的质量约束拦下："
            f"声明的 minimum_quality_retention "
            f"（{quality_blocked.get('minimum_quality_retention', 0)}）高于该方案切 "
            f"fp8 KV 后的合并质量保持率（权重精度 × KV dtype，"
            f"{quality_blocked.get('fp8_quality_retention', 0)}），"
            "本次未切换 dtype：请关注容量风险；若显存压力比这点质量损失更重要，"
            "可放宽约束或人工换更大显存的 GPU 池。"
        )
        noticed = True
    rising = summary.get("kv_high_rising")
    if rising:
        # 最近窗口越线、均值未达标：不做 dtype 切换，但也绝不能说「可接受」。
        click.echo(
            f"⚠️ 最近窗口 KV cache 利用率 {format_percent(rising.get('latest_kv', 0), reference=KV_CACHE_HIGH_THRESHOLD)} 已越过"
            f"高水位，但均值 {format_percent(rising.get('avg_kv', 0), reference=KV_CACHE_HIGH_THRESHOLD)}"
            f"（共 {rising.get('windows', 0)} 个窗口，截至最新已连续 "
            f"{rising.get('windows_above_high', 0)} 个窗口越线）"
            "尚未构成持续偏高：本次不切换 KV dtype，但不能据此认为部署健康——"
            "KV 正在逼近临界阈值，请盯住后续窗口，必要时降低 max_num_seqs 或换更大显存的池。"
        )
        noticed = True
    beyond = summary.get("load_beyond_plan")
    if beyond:
        # plan 的副本数/容量余量/延迟估算都是按 traffic 的速率算的。观测到 30 倍
        # 速率时，终端只打「无需调整：当前部署在可接受范围内」等于把「输入过期」
        # 说成了「已经调好」，运维拿着这句话就不会去重跑 plan。
        # planned_avg_rps 可选（schema 默认 None，手写/精简过的 plan 常常没有）：
        # `{None:.2f}` 会抛 TypeError，整个 reconcile 变成裸 traceback。
        planned_avg = beyond.get("planned_avg_rps")
        planned_avg_text = (
            f"、均值 {format_rate(planned_avg)} req/s" if planned_avg is not None else ""
        )
        click.echo(
            f"⚠️ 观测负载远超规划假设：telemetry 峰值 "
            f"{format_rate(beyond.get('observed_peak_rps', 0))} req/s，而本方案是按 "
            f"{format_rate(beyond.get('planned_peak_rps', 0))} req/s 峰值{planned_avg_text}规划的，"
            f"相差 {format_number(float(beyond.get('ratio', 0)))} 倍——"
            "报告里的副本数、容量余量与延迟估算都只对那个更小的负载成立："
            + (
                # 同周期已有动作（扩容 / OOM 降并发）时不能再说「本次不改配置」，
                # 否则同一屏上「建议操作」与「本次不改配置」互相打脸；也不能把它
                # 说成只是显存兜底——扩容本身就是按这份过期基线算出来的。
                "本次给出的动作是在这个过期基线上做的，不构成重新选型，"
                if has_actions
                else "本次不改配置说明的是「这份 telemetry 不构成改配置的依据」，"
            )
            + "请先用与实测速率相符的 traffic 重跑 plan，再谈选型是否正确。"
        )
        noticed = True
    over = summary.get("plan_over_capacity")
    if over:
        # plan 自身超出 GPU 上限时，后续扩容/缩容判断都建立在不成立的基线上；
        # 指标正常的轮次此前只会打印「当前部署在可接受范围内」，读者无从发现
        # 报告头里的 Replicas: 3 与 GPU Pool Capacity: 8 GPUs 互相矛盾。
        limit_label = {
            "GPU budget": "SLO 预算 maximum_gpu_count",
            "pool capacity": "池容量 gpu_pool_capacity",
        }.get(over.get("limit_name"), str(over.get("limit_name")))
        click.echo(
            f"⚠️ 当前 plan 自身就超出 GPU 上限："
            f"{over.get('replicas', 0)} 副本 × 每副本 {over.get('gpus_per_replica', 0)} 卡 = "
            f"{over.get('footprint', 0)} 卡，超过 {limit_label} 的 "
            f"{over.get('limit_value', 0)} 卡——"
            "报告里的扩容余量与成本估算都建立在这个不成立的基线上，"
            "请先修正 plan 或调整池容量/预算后重跑。"
        )
        noticed = True
    if summary.get("low_util_unactionable"):
        # 同周期已有显存压力时，本次主建议通常是「换更大显存的池」（OOM / KV 高位），
        # 此时再建议「换更小的池省钱」就是两条方向相反的换池建议。实测 OOM 12 次、
        # GPU 全程 10%、副本 1 时，CLI 上一行是 change_gpu_pool、下一行是「换更小的
        # GPU 池」，运维无法判断该往哪个方向换。
        memory_pressure = has_active_memory_pressure(summary)
        if memory_pressure:
            click.echo(
                "⚠️ GPU 利用率持续偏低，但本周期存在显存压力（OOM 或 KV 接近上限）："
                "此时不建议换用更小的 GPU 池，请先解决显存问题，之后再评估成本优化。"
            )
        else:
            click.echo(
                "⚠️ GPU 利用率持续偏低，但副本数已为 1，无法进一步缩容："
                "如需节省成本请人工评估更换更小的 GPU 池。"
            )
        noticed = True
    blocked = summary.get("low_util_blocked_by_kv")
    if blocked:
        # 成本信号与容量信号冲突：缩容会把单副本 KV 占用放大到 184%，执行即 OOM。
        click.echo(
            f"⚠️ GPU 利用率已连续 {blocked.get('windows', 0)} 个窗口偏低，但 KV cache 已到 "
            f"{format_percent(blocked.get('latest_kv', 0), reference=KV_CACHE_HIGH_THRESHOLD)}（均值 "
            f"{format_percent(blocked.get('avg_kv', 0), reference=KV_CACHE_HIGH_THRESHOLD)}）："
            f"从 {blocked.get('replicas', 0)} 缩到 "
            f"{max(blocked.get('replicas', 0) - 1, 1)} 个副本会让单副本承担约 "
            f"{format_percent(blocked.get('projected_kv', 0))} 的 KV 预算，本次不缩容。"
            "请先降低 max_num_seqs 或换更大显存的池。"
        )
        noticed = True
    shortfall = summary.get("scale_down_capacity_shortfall")
    if shortfall:
        # 缩容砍的是供给：规划时余量 21%（刚过 20% 门槛）缩掉一半副本后，同一份
        # 规划负载下的余量变成 −58%。摘要只写「GPU 偏低，缩容」等于把成本优化
        # 说成无损操作，必须把执行后的投影与复核要求写出来。
        click.echo(
            f"⚠️ 缩容会把容量余量压到声明下限以下：plan 以 "
            f"{shortfall.get('replicas', 0)} 个副本规划时余量为 "
            f"{format_percent(shortfall.get('planned_headroom', 0), reference=shortfall.get('minimum_headroom', 0))}（门槛 "
            f"{format_percent(shortfall.get('minimum_headroom', 0))}），按当前观测负载缩到 "
            f"{shortfall.get('target_replicas', 0)} 个副本后，同一份规划流量下余量约为 "
            f"{format_percent(shortfall.get('projected_headroom', 0), reference=shortfall.get('minimum_headroom', 0))}。缩容依据的是实测低负载，"
            "若流量回到规划峰值这份配置将不再成立：请先用实测速率重跑 plan，再把它"
            "当作正确的选型。"
        )
        noticed = True
    # 已确认的延迟违反 + 本轮动作不处置它：动作照常打印，但不能让它把延迟越线挤掉。
    for key, metric in (
        ("unaddressed_ttft_violations", "TTFT"),
        ("unaddressed_itl_violations", "ITL"),
    ):
        unaddressed = summary.get(key) or {}
        if not unaddressed:
            continue
        elapsed = (
            f"已连续 {unaddressed.get('windows', 0)} 个窗口违反 {metric} SLO"
            f"（最近窗口 {format_number(unaddressed.get('latest_ms', 0), reference=unaddressed.get('threshold_ms', 0))}ms > 阈值 "
            f"{format_number(unaddressed.get('threshold_ms', 0))}ms）"
        )
        if unaddressed.get("mitigating"):
            click.echo(
                f"⚠️ {elapsed}，但本轮建议的 {unaddressed.get('action', '')} 不是按这条 "
                "SLO 选的档（它服务的是另一路信号，只是顺带降低排队）：执行后需复测该"
                "指标，仍可能需要为它单独安排动作。"
            )
        else:
            click.echo(
                f"⚠️ {elapsed}，但本轮建议的 {unaddressed.get('action', '')} 针对的是"
                "显存压力/成本，并不处置这条延迟违反：执行后需复测延迟，扩容/换池等"
                "容量动作仍需另行安排。"
            )
        noticed = True
    # 信号已出现但没有对应动作：未达确认阈值与已达阈值但被压制都要如实披露。
    for key, metric, need in (
        ("pending_ttft_violations", "TTFT", CONSECUTIVE_WINDOWS_SCALE_UP),
        ("pending_itl_violations", "ITL", CONSECUTIVE_WINDOWS_SCALE_UP),
    ):
        windows_seen = summary.get(key, 0)
        if not windows_seen:
            continue
        if windows_seen >= need:
            # 唯一会压制已确认信号的是冷却期：`SafeguardEngine.is_allowed` 只有
            # 冷却与「单次单操作」两条规则，错误率偏高只做提示、从不拦动作。
            # 此前这里写「可能被冷却期或错误率门禁压制」：一是点名了代码里不存在的
            # 门禁，二是同一屏上一行已经写明「被压制建议：scale_replicas…触发原因：
            # TTFT SLO violated for 4 consecutive windows」，把已知答案退回成待
            # 排查项，运维会去核对一个不存在的原因。
            blocked = summary.get("cooldown_blocked_action") or {}
            if summary.get("cooldown_blocked") and blocked.get("origin") == metric.lower():
                detail = ""
                if blocked.get("action"):
                    target = (
                        blocked.get("to_value")
                        if blocked.get("to_value") != ""
                        else "（需人工指定目标池）"
                    )
                    detail = (
                        f"（被压制建议：{blocked['action']}，{blocked.get('field')} "
                        f"{blocked.get('from_value')} -> {target}）"
                    )
                click.echo(
                    f"⚠️ 已连续 {windows_seen} 个窗口违反 {metric} SLO（已达 "
                    f"{need} 窗口确认阈值），本该执行的变更处于上次操作的冷却期内被"
                    f"压制{detail}：冷却期结束后会自动重新评估，通常无需人工介入。"
                )
            elif summary.get("cooldown_blocked"):
                detail = ""
                if blocked.get("action"):
                    target = (
                        blocked.get("to_value")
                        if blocked.get("to_value") != ""
                        else "（需人工指定目标池）"
                    )
                    detail = (
                        f"（被压制建议：{blocked['action']}，{blocked.get('field')} "
                        f"{blocked.get('from_value')} -> {target}，针对的是其他信号，"
                        f"并非 {metric} 违反）"
                    )
                click.echo(
                    f"⚠️ 已连续 {windows_seen} 个窗口违反 {metric} SLO（已达 "
                    f"{need} 窗口确认阈值），但本轮未产出针对 {metric} 的可执行动作；"
                    f"本轮候选处于上次操作的冷却期内被压制{detail}：冷却期结束后会自动"
                    "重新评估，如违反持续请核对 decision_log 中的信号与守卫记录。"
                )
            else:
                click.echo(
                    f"⚠️ 已连续 {windows_seen} 个窗口违反 {metric} SLO（已达 "
                    f"{need} 窗口确认阈值），但本次未产出可执行动作：请核对 "
                    "decision_log 里的信号与守卫记录后再决定是否人工介入。"
                )
            noticed = True
        else:
            click.echo(
                f"⚠️ 已连续 {windows_seen} 个窗口违反 {metric} SLO，"
                f"未达 {need} 窗口确认阈值：本次不操作，继续观察。"
            )
            noticed = True
    # 单副本无法缩容 / 缩容被 KV 投影拦下这两种原因在上方已有专门文案，
    # 再补一条「可能被冷却期、错误率门禁或 KV 投影约束拦下：请核对原因」既重复，
    # 又把真实原因（副本数已为 1 / KV 投影超出预算）排除在猜测列表之外，
    # 反而误导排查方向。
    low_util_explained = bool(
        summary.get("low_util_unactionable") or summary.get("low_util_blocked_by_kv")
    )
    pending_low = 0 if low_util_explained else summary.get("pending_low_util_windows", 0)
    if pending_low >= CONSECUTIVE_WINDOWS_SCALE_DOWN:
        blocked = summary.get("cooldown_blocked_action") or {}
        # 只有当被压制的建议就是「缩容」时，冷却期才是这次没缩容的确切原因；
        # 被压制的是别的动作（比如换池）时，仍按未知原因提示人工核对。
        cooldown_explains = bool(
            summary.get("cooldown_blocked")
            and blocked.get("action") == "scale_replicas"
            and blocked.get("to_value") != ""
            and int(blocked.get("to_value", 0))
            < int(blocked.get("from_value", 0) or 0)
        )
        if cooldown_explains:
            # 原因已知（上一条被压制建议已写明是缩容、且触发原因是低负载）：
            # 再补「可能被冷却期/错误率/投影拦下」的猜测列表，等于把已知答案
            # 退回成待排查项，运维会去做无意义的人工核对。
            click.echo(
                f"⚠️ 已连续 {pending_low} 个窗口 GPU 利用率偏低（已达 "
                f"{CONSECUTIVE_WINDOWS_SCALE_DOWN} 窗口确认阈值），但本次处于冷却期"
                "未缩容（见上一条被压制建议）：冷却期结束后会重新评估，通常无需人工介入。"
            )
        else:
            # 剩下的情形只有两种，都不该写成猜测列表（尤其「错误率门禁」这个
            # 机制在代码里并不存在：错误率偏高只挂提示，从不拦动作）：
            # - 同轮有扩容方向信号：缩容候选被主动抑制，未提出（冷却期只是压住了
            #   那条扩容建议），不能写成「含缩容都被冷却压制」；
            # - 冷却期内被压制的是别的建议：所有已生成候选都被冷却拦下；
            # - 根本没产出候选：原因在 decision_log 里，让读者按线索核对。
            if summary.get("low_util_deferred_for_scaling"):
                click.echo(
                    f"⚠️ 已连续 {pending_low} 个窗口 GPU 利用率偏低（已达 "
                    f"{CONSECUTIVE_WINDOWS_SCALE_DOWN} 窗口确认阈值），但本轮存在"
                    "扩容方向信号（见上一条被压制建议），未同时提出缩容：冷却期结束"
                    "后会重新评估，通常无需人工介入。"
                )
            elif summary.get("cooldown_blocked"):
                click.echo(
                    f"⚠️ 已连续 {pending_low} 个窗口 GPU 利用率偏低（已达 "
                    f"{CONSECUTIVE_WINDOWS_SCALE_DOWN} 窗口确认阈值），但本次处于"
                    "冷却期，候选建议被压制（见上一条被压制建议）："
                    "冷却期结束后会重新评估，通常无需人工介入。"
                )
            else:
                click.echo(
                    f"⚠️ 已连续 {pending_low} 个窗口 GPU 利用率偏低（已达 "
                    f"{CONSECUTIVE_WINDOWS_SCALE_DOWN} 窗口确认阈值），但本次未缩容："
                    "请核对 decision_log 里的信号与守卫记录后再决定是否人工介入。"
                )
        noticed = True
    elif pending_low:
        click.echo(
            f"已连续 {pending_low} 个窗口 GPU 利用率偏低，"
            f"未达 {CONSECUTIVE_WINDOWS_SCALE_DOWN} 窗口确认阈值：本次不缩容，继续观察。"
        )
        noticed = True
    return noticed


if __name__ == "__main__":
    main()
