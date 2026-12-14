"""Profile 查询与缺失处理."""

import logging
from collections import Counter

from autopilot.estimator.memory import DEFAULT_RUNTIME_OVERHEAD_GB
from autopilot.models.profile import (
    DEFAULT_COMMUNICATION_PENALTY,
    ProfilesConfig,
    RuntimeProfile,
)

logger = logging.getLogger(__name__)

#: 会产生「校准数据不足」语义的降级来源 → 汇总告警里的中文标签.
#: TP 插值不在其中：同卡/同后端/同精度的 TP 外推属于正常路径（置信度 0.7 已在
#: 报告的 Confidence 一节可见），把它也列进告警只会抬高噪声。
DEGRADED_SOURCES = {"scaled": "跨 GPU 缩放", "default": "保守默认值"}

#: 汇总告警里最多列出的示例组合数（完整清单在 DEBUG 日志里）.
MAX_DEGRADED_SAMPLES = 3


class ProfileLookupResult:
    """Profile 查询结果，包含置信度."""

    def __init__(
        self,
        profile: RuntimeProfile,
        source: str,  # "exact" | "interpolated" | "scaled" | "default"
        confidence: float,
    ):
        self.profile = profile
        self.source = source
        self.confidence = confidence


class ProfileLookup:
    """Profile 查询引擎，支持多级 fallback.

    查询结果按 ``(gpu_type, backend, precision, tp)`` 缓存：同一组参数在 Plan
    流程里会被候选生成器（取运行时开销/吞吐）与评分器（估延迟/余量）各查一次，
    不缓存时同一条降级告警会打印两遍——日志里看起来像两个独立问题，且重复做
    插值/缩放计算。
    """

    def __init__(self, profiles: ProfilesConfig):
        self.profiles = profiles.profiles
        self._cache: dict[tuple[str, str, str, int], ProfileLookupResult] = {}
        # 各级匹配（exact/interpolated/scaled/default）按查询组合去重计数：
        # 无解时要能回答「这个结论是不是建立在没有校准数据的默认画像上」。
        self.source_counts: Counter[str] = Counter()
        # 降级组合明细：逐条打 WARNING 时 3 个示例场景首跑就刷出十余行同一件事，
        # 聚合成一条汇总（见 degradation_warning）才有可操作性。
        self.degraded_combos: dict[str, list[tuple[str, str, str, int]]] = {}

    @property
    def default_hits(self) -> int:
        """完全无校准数据（走保守默认画像）的查询组合数."""
        return self.source_counts["default"]

    @property
    def degraded_hits(self) -> int:
        """缺少校准数据（跨 GPU 缩放 + 保守默认）的查询组合数."""
        return sum(len(v) for v in self.degraded_combos.values())

    def degradation_warning(self) -> str | None:
        """把逐组合降级聚合成一条汇总提示；无降级时返回 ``None``.

        「sglang/fp8 在 H800 与 L40S 上都没有画像」这类问题对每个 tp 都会触发一次
        降级，逐条告警会把日志刷满却看不出该补哪几条。汇总里给出「缺多少组合 /
        多少种 gpu+backend+precision / 示例是哪几条」，用户只需补一轮画像。
        """
        if not self.degraded_combos:
            return None

        parts: list[str] = []
        samples: list[str] = []
        seen_configs: set[tuple[str, str, str]] = set()
        for source, label in DEGRADED_SOURCES.items():
            combos = self.degraded_combos.get(source, [])
            if not combos:
                continue
            configs = {(g, b, p) for g, b, p, _ in combos}
            seen_configs |= configs
            parts.append(f"{label} {len(combos)} 个组合")
            for gpu, backend, precision, _ in combos:
                if len(samples) >= MAX_DEGRADED_SAMPLES:
                    break
                name = f"{gpu}/{backend}/{precision}"
                if name not in samples:
                    samples.append(name)

        message = (
            f"profile 覆盖不足：{self.degraded_hits} 个 "
            "(gpu_type, backend, precision, tp) 组合没有校准画像"
            f"（{'、'.join(parts)}；涉及 {len(seen_configs)} 种 gpu/backend/precision），"
            "这些组合的估算置信度降至 0.5 或 0.3"
        )
        if samples:
            message += f"；请补齐 runtime_profiles.yaml，例如 {'、'.join(samples)}"
        return message + "（逐组合明细见 DEBUG 日志）"

    def _remember(
        self, source: str, gpu_type: str, backend: str, precision: str, tp: int
    ) -> None:
        """按查询组合记录来源：用于汇总告警与「无解时是否缺画像」的判断."""
        self.source_counts[source] += 1
        if source in DEGRADED_SOURCES:
            self.degraded_combos.setdefault(source, []).append(
                (gpu_type, backend, precision, tp)
            )

    def lookup(
        self,
        gpu_type: str,
        backend: str,
        precision: str,
        tp: int,
    ) -> ProfileLookupResult:
        """查找最匹配的 profile.

        查找策略:
        1. 精确匹配
        2. 同 GPU + 后端，不同 TP → 线性插值
        3. 同代 GPU 缩放
        4. 保守默认
        """
        key = (gpu_type, backend, precision, tp)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        result = self._lookup_uncached(gpu_type, backend, precision, tp)
        self._cache[key] = result
        return result

    def _lookup_uncached(
        self,
        gpu_type: str,
        backend: str,
        precision: str,
        tp: int,
    ) -> ProfileLookupResult:
        result = self._resolve(gpu_type, backend, precision, tp)
        self._remember(result.source, gpu_type, backend, precision, tp)
        return result

    def _resolve(
        self,
        gpu_type: str,
        backend: str,
        precision: str,
        tp: int,
    ) -> ProfileLookupResult:
        # 1. 精确匹配
        exact = self._exact_match(gpu_type, backend, precision, tp)
        if exact:
            return ProfileLookupResult(exact, source="exact", confidence=1.0)

        # 2. 同 GPU + 后端 + 精度，不同 TP → 插值
        interpolated = self._interpolate_tp(gpu_type, backend, precision, tp)
        if interpolated:
            logger.debug(
                "profile 降级为 TP 插值: %s/%s/%s tp=%d (confidence=0.7)",
                gpu_type,
                backend,
                precision,
                tp,
            )
            return ProfileLookupResult(
                interpolated, source="interpolated", confidence=0.7
            )

        # 3. 同代 GPU 缩放（简化：取同后端+精度+tp 的任意 GPU profile，
        #    按保守系数缩放：吞吐 ×0.8、延迟 ×1.2）
        scaled = self._scale_gpu(gpu_type, backend, precision, tp)
        if scaled:
            logger.debug(
                "profile 降级为跨 GPU 缩放: %s/%s/%s tp=%d (confidence=0.5)",
                gpu_type,
                backend,
                precision,
                tp,
            )
            return ProfileLookupResult(scaled, source="scaled", confidence=0.5)

        # 4. 保守默认
        logger.debug(
            "无匹配 profile，使用保守默认值: %s/%s/%s tp=%d (confidence=0.3)",
            gpu_type,
            backend,
            precision,
            tp,
        )
        default = self._default_profile(gpu_type, backend, precision, tp)
        return ProfileLookupResult(default, source="default", confidence=0.3)

    def _exact_match(
        self, gpu_type: str, backend: str, precision: str, tp: int
    ) -> RuntimeProfile | None:
        for p in self.profiles:
            if (
                p.gpu_type == gpu_type
                and p.backend == backend
                and p.precision == precision
                and p.tp == tp
            ):
                return p
        return None

    def _interpolate_tp(
        self, gpu_type: str, backend: str, precision: str, tp: int
    ) -> RuntimeProfile | None:
        """同 GPU/backend/precision 下，不同 TP 的 profile 进行线性插值."""
        same_config = [
            p
            for p in self.profiles
            if p.gpu_type == gpu_type
            and p.backend == backend
            and p.precision == precision
        ]
        if len(same_config) < 1:
            return None

        # 只有单档 profile：按 TP 缩放（同 GPU/后端/精度，可信度高于跨 GPU 缩放）
        if len(same_config) == 1:
            return self._scale_tp(same_config[0], tp)

        # 找到最近的上下界
        sorted_profiles = sorted(same_config, key=lambda p: p.tp)
        lower = None
        upper = None
        for p in sorted_profiles:
            if p.tp <= tp:
                lower = p
            if p.tp >= tp and upper is None:
                upper = p

        if lower is None or upper is None or lower.tp == upper.tp:
            # 只有一侧，用最近的（same_config 非空保证二者不同时为 None）
            nearest = lower or upper
            assert nearest is not None
            return self._scale_tp(nearest, tp)

        # 线性插值
        ratio = (tp - lower.tp) / (upper.tp - lower.tp)
        return RuntimeProfile(
            gpu_type=gpu_type,
            backend=backend,
            precision=precision,
            tp=tp,
            maximum_prefill_tokens_per_second=(
                lower.maximum_prefill_tokens_per_second
                + ratio
                * (
                    upper.maximum_prefill_tokens_per_second
                    - lower.maximum_prefill_tokens_per_second
                )
            ),
            maximum_decode_tokens_per_second=(
                lower.maximum_decode_tokens_per_second
                + ratio
                * (
                    upper.maximum_decode_tokens_per_second
                    - lower.maximum_decode_tokens_per_second
                )
            ),
            base_ttft_ms=(
                lower.base_ttft_ms + ratio * (upper.base_ttft_ms - lower.base_ttft_ms)
            ),
            base_itl_ms=(
                lower.base_itl_ms + ratio * (upper.base_itl_ms - lower.base_itl_ms)
            ),
            runtime_memory_overhead_gb=(
                lower.runtime_memory_overhead_gb
                + ratio
                * (upper.runtime_memory_overhead_gb - lower.runtime_memory_overhead_gb)
            ),
            # 通信惩罚按「拓扑取两档较大值」合并：此前整体取下档，若两档 profile
            # 声明的惩罚不同（如 pcie 1.33 与 1.4），插值结果会比上档更乐观，
            # 延迟被系统性低估。插值不应优于任一实测档位。
            communication_penalty={
                key: max(
                    lower.communication_penalty.get(key, 0.0),
                    upper.communication_penalty.get(key, 0.0),
                )
                for key in lower.communication_penalty.keys()
                | upper.communication_penalty.keys()
            },
        )

    def _scale_tp(self, base: RuntimeProfile, target_tp: int) -> RuntimeProfile:
        """根据 TP 变化线性缩放."""
        tp_ratio = target_tp / base.tp
        # 延迟随 TP 偏离基线的幅度单调增加（无论增大或缩小，单一 rank 的工作量都更偏离最优）
        tp_delta = abs(target_tp - base.tp)
        return RuntimeProfile(
            gpu_type=base.gpu_type,
            backend=base.backend,
            precision=base.precision,
            tp=target_tp,
            # TP 增大 → prefill 吞吐近似线性增长
            maximum_prefill_tokens_per_second=base.maximum_prefill_tokens_per_second
            * tp_ratio,
            # TP 增大 → decode 吞吐增长但受通信开销限制，用 0.8 系数
            maximum_decode_tokens_per_second=base.maximum_decode_tokens_per_second
            * (tp_ratio**0.8),
            # TP 偏离基线越大 → 延迟略有增加（通信/负载不均衡）
            base_ttft_ms=base.base_ttft_ms * (1 + 0.05 * tp_delta),
            base_itl_ms=base.base_itl_ms * (1 + 0.03 * tp_delta),
            runtime_memory_overhead_gb=base.runtime_memory_overhead_gb,
            communication_penalty=base.communication_penalty,
        )

    def _scale_gpu(
        self, gpu_type: str, backend: str, precision: str, tp: int
    ) -> RuntimeProfile | None:
        """跨 GPU 类型缩放（简化版：找到同 backend+precision+tp 的 profile）."""
        candidates = [
            p
            for p in self.profiles
            if p.backend == backend and p.precision == precision and p.tp == tp
        ]
        if not candidates:
            # 放宽 tp 约束，再按与原 tp 的接近程度选择
            candidates = [
                p
                for p in self.profiles
                if p.backend == backend and p.precision == precision
            ]
        if not candidates:
            return None

        # 确定性且保守的选点：优先取 TP 最接近的 profile；TP 距离并列时取吞吐
        # **最低**者。此前取吞吐最高者，等价于用最强 GPU 的实测值外推弱卡：
        # 查询 L40S-48GB 而 profiles 里同时有 H100-80GB(20000 tok/s) 与
        # A100-40GB(6000 tok/s) 时，会得到 H100×0.8=16000 的 decode 吞吐，
        # 比最保守取值高 3.3 倍，使 SLO 不可行的配置看起来可行。
        base = min(
            candidates,
            key=lambda p: (abs(p.tp - tp), p.maximum_decode_tokens_per_second),
        )
        # 基准 profile 的 TP 可能不等于目标 TP（上一步放宽了 tp 约束）：先按
        # TP 缩放，再叠加跨 GPU 的保守惩罚，避免不同目标 TP 得到相同吞吐。
        tp_scaled = self._scale_tp(base, tp)
        scaled = RuntimeProfile(
            gpu_type=gpu_type,
            backend=backend,
            precision=precision,
            tp=tp,
            maximum_prefill_tokens_per_second=(
                tp_scaled.maximum_prefill_tokens_per_second * 0.8
            ),
            maximum_decode_tokens_per_second=(
                tp_scaled.maximum_decode_tokens_per_second * 0.8
            ),
            base_ttft_ms=tp_scaled.base_ttft_ms * 1.2,
            base_itl_ms=tp_scaled.base_itl_ms * 1.2,
            runtime_memory_overhead_gb=base.runtime_memory_overhead_gb,
            communication_penalty=base.communication_penalty,
        )
        return self._cap_by_measured(scaled)

    def _cap_by_measured(self, estimate: RuntimeProfile) -> RuntimeProfile:
        """把跨 GPU 缩放结果封顶在「目标 GPU 自身已实测的最优档位」之内.

        缩放基准来自**另一张卡**，统一的 ×0.8 / ×1.2 折扣并不知道目标卡比基准卡
        强还是弱。查询 L40S-48GB/vllm/bf16 时基准是 H800 的 bf16 实测
        （24000 tok/s），折扣后得到 19200 tok/s、TTFT 180ms，反而优于同一张 L40S
        上实测的 fp8 档位（15000 tok/s、TTFT 250ms）：bf16 比 fp8 吞吐更高、延迟
        更低在物理上不可能，却会让 bf16 在排序中胜出（同时还多占显存）。因此逐指标
        取「估算值与同卡实测值中更保守者」；实测档位先按 TP 缩放到目标 TP 再比较
        （吞吐随 TP 变化，跨 TP 直接比较会引入新的失真）。
        """
        measured = [
            p
            for p in self.profiles
            if p.gpu_type == estimate.gpu_type and p.backend == estimate.backend
        ]
        if not measured:
            return estimate
        at_tp = [
            p if p.tp == estimate.tp else self._scale_tp(p, estimate.tp)
            for p in measured
        ]
        return RuntimeProfile(
            gpu_type=estimate.gpu_type,
            backend=estimate.backend,
            precision=estimate.precision,
            tp=estimate.tp,
            maximum_prefill_tokens_per_second=min(
                estimate.maximum_prefill_tokens_per_second,
                max(p.maximum_prefill_tokens_per_second for p in at_tp),
            ),
            maximum_decode_tokens_per_second=min(
                estimate.maximum_decode_tokens_per_second,
                max(p.maximum_decode_tokens_per_second for p in at_tp),
            ),
            base_ttft_ms=max(
                estimate.base_ttft_ms, min(p.base_ttft_ms for p in at_tp)
            ),
            base_itl_ms=max(estimate.base_itl_ms, min(p.base_itl_ms for p in at_tp)),
            # 运行时开销是「卡 + 后端」的属性：估算值不应低于同卡实测到的开销，
            # 否则跨 GPU 缩放会系统性低估显存占用。
            runtime_memory_overhead_gb=max(
                estimate.runtime_memory_overhead_gb,
                max(p.runtime_memory_overhead_gb for p in at_tp),
            ),
            communication_penalty=estimate.communication_penalty,
        )

    def _default_profile(
        self, gpu_type: str, backend: str, precision: str, tp: int
    ) -> RuntimeProfile:
        """完全无数据时的保守默认值.

        运行时开销复用 ``DEFAULT_RUNTIME_OVERHEAD_GB``（与无 profile_lookup
        时的回退值同一来源）：此前此处硬编码 8.0，而候选生成器在未提供
        profile_lookup 时回退 7.0，同一个「无数据」场景出现两个不同的默认显存
        开销，使显存可行性与峰值估算随调用路径漂移。
        """
        return RuntimeProfile(
            gpu_type=gpu_type,
            backend=backend,
            precision=precision,
            tp=tp,
            maximum_prefill_tokens_per_second=5000.0,  # 保守估计
            maximum_decode_tokens_per_second=1000.0,
            base_ttft_ms=300.0,
            base_itl_ms=30.0,
            runtime_memory_overhead_gb=DEFAULT_RUNTIME_OVERHEAD_GB,
            # 与 RuntimeProfile 的默认惩罚同源（NVLink 1.0 / PCIe 1.35），
            # 此前这里另写 1.5，与文档（PCIe 1.3~1.4）和模型默认都不一致。
            communication_penalty=dict(DEFAULT_COMMUNICATION_PENALTY),
        )
