"""Profile 查询测试."""

import pytest

from autopilot.estimator.profile_lookup import ProfileLookup
from autopilot.models.profile import (
    DEFAULT_COMMUNICATION_PENALTY,
    ProfilesConfig,
    RuntimeProfile,
)


@pytest.fixture
def profiles():
    return ProfilesConfig(
        profiles=[
            RuntimeProfile(
                gpu_type="H800-80GB",
                backend="vllm",
                precision="bf16",
                tp=2,
                maximum_prefill_tokens_per_second=13000,
                maximum_decode_tokens_per_second=2000,
                base_ttft_ms=200,
                base_itl_ms=22,
            ),
            RuntimeProfile(
                gpu_type="H800-80GB",
                backend="vllm",
                precision="bf16",
                tp=8,
                maximum_prefill_tokens_per_second=40000,
                maximum_decode_tokens_per_second=5000,
                base_ttft_ms=180,
                base_itl_ms=20,
            ),
            RuntimeProfile(
                gpu_type="H800-80GB",
                backend="vllm",
                precision="fp8",
                tp=4,
                maximum_prefill_tokens_per_second=30000,
                maximum_decode_tokens_per_second=4200,
                base_ttft_ms=130,
                base_itl_ms=16,
            ),
        ]
    )


class TestProfileLookup:
    """Profile 查询测试集."""

    def test_exact_match(self, profiles):
        """验证: 精确匹配."""
        lookup = ProfileLookup(profiles=profiles)
        result = lookup.lookup("H800-80GB", "vllm", "fp8", 4)
        assert result.source == "exact"
        assert result.confidence == 1.0
        assert result.profile.tp == 4

    def test_interpolation(self, profiles):
        """验证: 同 GPU 不同 TP 插值."""
        lookup = ProfileLookup(profiles=profiles)
        result = lookup.lookup("H800-80GB", "vllm", "bf16", 4)
        assert result.source == "interpolated"
        assert result.confidence < 1.0
        # 插值结果应在 tp=2 和 tp=8 之间
        assert result.profile.maximum_prefill_tokens_per_second > 13000
        assert result.profile.maximum_prefill_tokens_per_second < 40000

    def test_missing_falls_to_default(self, profiles):
        """验证: 完全缺失时返回保守默认."""
        lookup = ProfileLookup(profiles=profiles)
        result = lookup.lookup("UNKNOWN-GPU", "unknown_backend", "int4", 16)
        assert result.source == "default"
        assert result.confidence <= 0.3

    def test_low_confidence_on_scaled(self, profiles):
        """验证: 跨 GPU 缩放时置信度低."""
        lookup = ProfileLookup(profiles=profiles)
        result = lookup.lookup("L40S-48GB", "vllm", "bf16", 2)
        assert result.confidence < 0.8

    def test_repeated_lookup_hits_cache(self, profiles, caplog):
        """回归: 同一组参数重复查询只统计/只记一条明细，并返回同一份结果.

        Plan 流程里候选生成器与评分器各查一次同样的 (gpu, backend, precision, tp)，
        不缓存时同一组合会被降级计数两次、明细里也出现两遍。
        """
        import logging

        lookup = ProfileLookup(profiles=profiles)
        with caplog.at_level(logging.DEBUG):
            first = lookup.lookup("UNKNOWN-GPU", "unknown_backend", "int4", 16)
            second = lookup.lookup("UNKNOWN-GPU", "unknown_backend", "int4", 16)
        assert first is second
        assert lookup.source_counts["default"] == 1
        assert lookup.degraded_combos["default"] == [
            ("UNKNOWN-GPU", "unknown_backend", "int4", 16)
        ]
        # 逐组合明细是 DEBUG：WARNING 不应被单次查询触发（否则示例首跑就刷屏）
        details = [
            r
            for r in caplog.records
            if "保守默认值" in r.getMessage() and r.levelno == logging.DEBUG
        ]
        assert len(details) == 1
        assert not [r for r in caplog.records if r.levelno == logging.WARNING]

    def test_scaled_pick_is_conservative_on_tie(self):
        """回归: 跨 GPU 缩放的基准选点在 TP 距离并列时取**吞吐最低**者.

        并列时取吞吐最高的 profile，等价于用最强 GPU 的实测值外推弱卡：查询
        L40S-48GB（弱于两者）却拿到 H100 的吞吐 ×0.8，比最保守取值高 3.3 倍，
        会让 SLO 不可行的配置看起来可行。
        """
        lookup = ProfileLookup(
            profiles=ProfilesConfig(
                profiles=[
                    RuntimeProfile(
                        gpu_type="H100-80GB",
                        backend="vllm",
                        precision="bf16",
                        tp=8,
                        maximum_prefill_tokens_per_second=60000.0,
                        maximum_decode_tokens_per_second=20000.0,
                        base_ttft_ms=200.0,
                        base_itl_ms=20.0,
                    ),
                    RuntimeProfile(
                        gpu_type="A100-40GB",
                        backend="vllm",
                        precision="bf16",
                        tp=8,
                        maximum_prefill_tokens_per_second=20000.0,
                        maximum_decode_tokens_per_second=6000.0,
                        base_ttft_ms=250.0,
                        base_itl_ms=25.0,
                    ),
                ]
            )
        )
        result = lookup.lookup("L40S-48GB", "vllm", "bf16", 8)
        assert result.source == "scaled"
        # 取 A100(6000) 而非 H100(20000)，再叠加 0.8 保守惩罚
        assert result.profile.maximum_decode_tokens_per_second == 6000.0 * 0.8
        assert result.profile.maximum_prefill_tokens_per_second == 20000.0 * 0.8

    def test_default_profile_uses_shared_penalty_constant(self, unmatched_profiles):
        """回归: 「无匹配 profile」兜底的通信惩罚必须与模型默认同源.

        此前这里另写 pcie=1.5，而 RuntimeProfile 默认与文档（PCIe 1.3~1.4）都是
        1.35，同一概念出现第三套数字，默认档的延迟估算会莫名比文档偏慢 11%。
        """
        result = ProfileLookup(profiles=unmatched_profiles).lookup(
            "H800-80GB", "vllm", "bf16", 1
        )
        assert result.source == "default"
        assert result.profile.communication_penalty == DEFAULT_COMMUNICATION_PENALTY
        assert result.profile.communication_penalty["pcie"] == 1.35

    def test_interpolated_penalty_is_not_optimistic(self):
        """回归: TP 插值后通信惩罚取两档较大值，不得比任一实测档更乐观.

        此前整体套装取下档，当两档 profile 声明的 pcie 惩罚不同（1.33 vs 1.4）时，
        插值结果会比上档更乐观，延迟被系统性低估。
        """
        lookup = ProfileLookup(
            profiles=ProfilesConfig(
                profiles=[
                    RuntimeProfile(
                        gpu_type="H800-80GB",
                        backend="vllm",
                        precision="bf16",
                        tp=4,
                        maximum_prefill_tokens_per_second=10000.0,
                        maximum_decode_tokens_per_second=2000.0,
                        base_ttft_ms=200.0,
                        base_itl_ms=20.0,
                        communication_penalty={"nvlink": 1.0, "pcie": 1.33},
                    ),
                    RuntimeProfile(
                        gpu_type="H800-80GB",
                        backend="vllm",
                        precision="bf16",
                        tp=8,
                        maximum_prefill_tokens_per_second=18000.0,
                        maximum_decode_tokens_per_second=3600.0,
                        base_ttft_ms=180.0,
                        base_itl_ms=18.0,
                        communication_penalty={"nvlink": 1.0, "pcie": 1.4},
                    ),
                ]
            )
        )
        result = lookup.lookup("H800-80GB", "vllm", "bf16", 6)
        assert result.source == "interpolated"
        assert result.profile.communication_penalty["pcie"] == 1.4
        assert result.profile.communication_penalty["nvlink"] == 1.0

    def test_no_matching_profiles(self, unmatched_profiles):
        """验证: 画像存在但没有一条匹配时不崩溃，降级到保守默认."""
        lookup = ProfileLookup(profiles=unmatched_profiles)
        result = lookup.lookup("H800-80GB", "vllm", "bf16", 4)
        assert result.source == "default"
        assert result.confidence <= 0.3
        assert result.profile is not None
        assert lookup.default_hits == 1

    def test_source_counts_dedup_repeated_lookup(self, unmatched_profiles):
        """回归: 同一组合重复查询只计一次.

        候选生成器与评分器会各查一次同一组合，按调用次数累计会让无解提示里的
        「N 个组合没有校准画像」翻倍。
        """
        lookup = ProfileLookup(unmatched_profiles)
        for _ in range(3):
            lookup.lookup("H800-80GB", "vllm", "bf16", 4)
        assert lookup.default_hits == 1
        assert sum(lookup.source_counts.values()) == 1

    def test_default_overhead_matches_shared_constant(self, profiles):
        """回归: 「无匹配 profile」的默认运行时开销须与全局默认同源.

        此前 _default_profile 硬编码 8.0，而候选生成器在未提供 profile_lookup
        时回退 DEFAULT_RUNTIME_OVERHEAD_GB=7.0：同一个「无数据」场景下，显存
        可行性/峰值估算会随调用路径（是否传入 lookup）给出两个不同的默认开销。
        """
        from autopilot.estimator.memory import DEFAULT_RUNTIME_OVERHEAD_GB
        from autopilot.planner.candidate_generator import (
            _resolve_profile,
            _resolve_runtime_overhead,
        )

        lookup = ProfileLookup(profiles=profiles)
        result = lookup.lookup("UNKNOWN-GPU", "unknown_backend", "int4", 16)
        assert result.source == "default"
        assert result.profile.runtime_memory_overhead_gb == DEFAULT_RUNTIME_OVERHEAD_GB
        # 传入 lookup 与不传 lookup 的两条回退路径必须得到同一默认开销
        assert _resolve_runtime_overhead(
            _resolve_profile(lookup, "UNKNOWN-GPU", "unknown_backend", "int4", 16)
        ) == _resolve_runtime_overhead(_resolve_profile(None, "UNKNOWN-GPU", "unknown_backend", "int4", 16))

    def test_single_config_scales_tp_not_cross_gpu(self):
        """验证: 同 GPU/后端/精度仅 1 档 profile 时，应按 TP 缩放（高可信）
        而非落到跨 GPU 缩放（低可信 + 错误地乘 0.8）。"""
        profiles = ProfilesConfig(
            profiles=[
                RuntimeProfile(
                    gpu_type="H800-80GB",
                    backend="vllm",
                    precision="bf16",
                    tp=2,
                    maximum_prefill_tokens_per_second=13000,
                    maximum_decode_tokens_per_second=2000,
                    base_ttft_ms=200,
                    base_itl_ms=22,
                ),
            ]
        )
        lookup = ProfileLookup(profiles=profiles)
        result = lookup.lookup("H800-80GB", "vllm", "bf16", 4)
        # 应为 TP 缩放（interpolated, conf=0.7），且 prefill 吞吐按 tp 比放大而非缩小
        assert result.source == "interpolated"
        assert result.confidence == 0.7
        assert result.profile.tp == 4
        assert result.profile.maximum_prefill_tokens_per_second > 13000

    def test_scale_gpu_accounts_for_target_tp(self):
        """验证: 跨 GPU 缩放时不同目标 TP 应得到不同吞吐.

        回归: 此前 _scale_gpu 直接对最近 TP 的基准乘 0.8，忽略目标 TP 差异，
        导致 tp=4 与 tp=8 返回完全相同吞吐。
        """
        profiles = ProfilesConfig(
            profiles=[
                RuntimeProfile(
                    gpu_type="H800-80GB",
                    backend="vllm",
                    precision="fp8",
                    tp=4,
                    maximum_prefill_tokens_per_second=30000,
                    maximum_decode_tokens_per_second=4200,
                    base_ttft_ms=130,
                    base_itl_ms=16,
                ),
            ]
        )
        lookup = ProfileLookup(profiles=profiles)
        scaled_tp4 = lookup.lookup("L40S-48GB", "vllm", "fp8", 4)
        scaled_tp8 = lookup.lookup("L40S-48GB", "vllm", "fp8", 8)
        assert scaled_tp4.source == "scaled"
        assert scaled_tp8.source == "scaled"
        # 更大的 TP → 更高 prefill 吞吐（在跨 GPU 惩罚之上叠加 TP 缩放）
        assert (
            scaled_tp8.profile.maximum_prefill_tokens_per_second
            > scaled_tp4.profile.maximum_prefill_tokens_per_second
        )

    def test_invalid_profile_tp_rejected(self):
        """验证: tp<1 的 profile 在构造期即被拒绝（避免 _scale_tp 除零）."""
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            RuntimeProfile(
                gpu_type="g",
                backend="b",
                precision="fp8",
                tp=0,
                maximum_prefill_tokens_per_second=1000,
                maximum_decode_tokens_per_second=100,
                base_ttft_ms=1,
                base_itl_ms=1,
            )

    def test_source_confidence_mapping_matches_docs(self, profiles):
        """回归: source→confidence 映射须与 docs/plan.md §4.6 一致.

        文档曾把标注写成 fact/estimated/assumed/unverified，与代码实际的
        exact/interpolated/scaled/default 不符。此用例把四档映射钉死，避免
        文档或代码再次单方面漂移。
        """
        lookup = ProfileLookup(profiles=profiles)
        assert lookup.lookup("H800-80GB", "vllm", "fp8", 4).confidence == 1.0
        assert lookup.lookup("H800-80GB", "vllm", "bf16", 4).confidence == 0.7
        assert lookup.lookup("L40S-48GB", "vllm", "bf16", 2).confidence == 0.5
        assert lookup.lookup("UNKNOWN", "unknown", "int4", 16).confidence == 0.3

        expected = {
            "exact": 1.0,
            "interpolated": 0.7,
            "scaled": 0.5,
            "default": 0.3,
        }
        for gpu, backend, precision, tp in [
            ("H800-80GB", "vllm", "fp8", 4),
            ("H800-80GB", "vllm", "bf16", 4),
            ("L40S-48GB", "vllm", "bf16", 2),
            ("UNKNOWN", "unknown", "int4", 16),
        ]:
            r = lookup.lookup(gpu, backend, precision, tp)
            assert expected[r.source] == r.confidence


class TestCommunicationPenalty:
    """communication_penalty 校验.

    回归: scorer 按 pool.topology 查此字典，未知键（拼写偏差）会被静默忽略，
    缺失键回退到硬编码 1.2；非正惩罚会算出物理上无意义的非正延迟。
    """

    def _make(self, penalty):
        return RuntimeProfile(
            gpu_type="H800-80GB",
            backend="vllm",
            precision="bf16",
            tp=4,
            maximum_prefill_tokens_per_second=24000,
            maximum_decode_tokens_per_second=3600,
            base_ttft_ms=150,
            base_itl_ms=18,
            communication_penalty=penalty,
        )

    def test_valid_penalty_accepted(self):
        p = self._make({"nvlink": 1.0, "pcie": 1.35})
        assert p.communication_penalty["pcie"] == 1.35

    def test_default_accepted(self):
        assert RuntimeProfile(
            gpu_type="g",
            backend="vllm",
            precision="bf16",
            tp=4,
            maximum_prefill_tokens_per_second=100,
            maximum_decode_tokens_per_second=100,
            base_ttft_ms=10,
            base_itl_ms=1,
        ).communication_penalty == {"nvlink": 1.0, "pcie": 1.35}

    @pytest.mark.parametrize("bad_key", ["pci-e", "PCIe", "nvlnk", "ib", ""])
    def test_unknown_topology_key_rejected(self, bad_key):
        """回归: 在覆盖全部已知拓扑的基础上额外含未知键，应由「未知键」分支拒绝.

        注意必须同时给出 nvlink 与 pcie，否则会先命中「缺失键」分支，无法真正
        验证未知键检测逻辑。
        """
        from pydantic import ValidationError

        with pytest.raises(ValidationError, match="未知拓扑键"):
            self._make({"nvlink": 1.0, "pcie": 1.35, bad_key: 1.0})

    @pytest.mark.parametrize("partial", [{"nvlink": 1.0}, {"pcie": 1.35}])
    def test_incomplete_topology_mapping_rejected(self, partial):
        """回归: 漏写某拓扑会让该拓扑静默回退到 scorer 硬编码的 1.2 惩罚."""
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            self._make(partial)

    @pytest.mark.parametrize("factor", [0.0, -1.0, -0.5])
    def test_non_positive_factor_rejected(self, factor):
        """回归: 非正惩罚因子应被拒绝（物理上会算出非正 TTFT/ITL）.

        同样需覆盖全部已知拓扑，确保命中「非正取值」分支而非缺失键分支。
        """
        from pydantic import ValidationError

        with pytest.raises(ValidationError, match="必须为正"):
            self._make({"nvlink": factor, "pcie": 1.35})


class TestProfilePrecision:
    """profile.precision 取值校验.

    回归: ProfileLookup 按 precision 精确匹配，拼写偏差（如 ``FP8``）会让精确
    匹配静默失败，降级为保守默认（置信度 1.0→0.3、吞吐被严重低估）。
    """

    def _make(self, precision):
        return RuntimeProfile(
            gpu_type="H800-80GB",
            backend="vllm",
            precision=precision,
            tp=4,
            maximum_prefill_tokens_per_second=24000,
            maximum_decode_tokens_per_second=3600,
            base_ttft_ms=150,
            base_itl_ms=18,
        )

    @pytest.mark.parametrize("ok", ["bf16", "fp16", "fp8", "int8", "int4"])
    def test_known_precision_accepted(self, ok):
        assert self._make(ok).precision == ok

    @pytest.mark.parametrize("bad", ["FP8", "bf-16", "fp8 ", "f16", ""])
    def test_unknown_precision_rejected(self, bad):
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            self._make(bad)


class TestCrossGpuCap:
    """跨 GPU 缩放结果封顶在「同卡实测最优档位」之内.

    回归: 缩放基准来自另一张卡，统一的 ×0.8/×1.2 折扣并不知道目标卡更强还是更弱。
    查询 L40S-48GB/vllm/bf16 时基准取 H800 的 bf16 实测，折扣后吞吐高于同一张
    L40S 上实测的 fp8 档位、延迟反而更低（bf16 比 fp8 更快在物理上不可能），
    会让 bf16 在排序中胜出且多占显存。
    """

    @pytest.fixture
    def profiles(self):
        return ProfilesConfig(
            profiles=[
                # 基准卡（更强）：bf16 实测
                RuntimeProfile(
                    gpu_type="H800-80GB",
                    backend="vllm",
                    precision="bf16",
                    tp=4,
                    maximum_prefill_tokens_per_second=24000,
                    maximum_decode_tokens_per_second=3600,
                    base_ttft_ms=150,
                    base_itl_ms=18,
                    runtime_memory_overhead_gb=7,
                ),
                # 目标卡（更弱）：只有 fp8 实测
                RuntimeProfile(
                    gpu_type="L40S-48GB",
                    backend="vllm",
                    precision="fp8",
                    tp=4,
                    maximum_prefill_tokens_per_second=15000,
                    maximum_decode_tokens_per_second=2200,
                    base_ttft_ms=250,
                    base_itl_ms=28,
                    runtime_memory_overhead_gb=5,
                ),
            ]
        )

    def test_estimate_never_beats_same_card_measured(self, profiles):
        lookup = ProfileLookup(profiles=profiles)
        measured = lookup.lookup("L40S-48GB", "vllm", "fp8", 4)
        estimate = lookup.lookup("L40S-48GB", "vllm", "bf16", 4)
        assert estimate.source == "scaled"
        assert (
            estimate.profile.maximum_prefill_tokens_per_second
            <= measured.profile.maximum_prefill_tokens_per_second
        )
        assert (
            estimate.profile.maximum_decode_tokens_per_second
            <= measured.profile.maximum_decode_tokens_per_second
        )
        assert estimate.profile.base_ttft_ms >= measured.profile.base_ttft_ms
        assert estimate.profile.base_itl_ms >= measured.profile.base_itl_ms

    @pytest.mark.parametrize("tp", [1, 2, 8])
    def test_cap_applies_beyond_measured_tp(self, profiles, tp):
        """实测档位只有 tp=4：其他 TP 先按 TP 缩放到目标 tp 再封顶，避免跨 TP 比较失真."""
        lookup = ProfileLookup(profiles=profiles)
        measured = lookup.lookup("L40S-48GB", "vllm", "fp8", tp)
        estimate = lookup.lookup("L40S-48GB", "vllm", "bf16", tp)
        assert (
            estimate.profile.maximum_prefill_tokens_per_second
            <= measured.profile.maximum_prefill_tokens_per_second
        )
        assert estimate.profile.base_ttft_ms >= measured.profile.base_ttft_ms

    def test_overhead_not_lower_than_measured(self, profiles):
        """运行时开销是「卡 + 后端」属性：估算值不应低于同卡实测值."""
        lookup = ProfileLookup(profiles=profiles)
        estimate = lookup.lookup("L40S-48GB", "vllm", "bf16", 4)
        assert estimate.profile.runtime_memory_overhead_gb >= 5

    def test_cap_skipped_without_same_card_measurement(self, profiles):
        """目标卡没有任何实测档位时不做封顶，保留原有跨 GPU 缩放行为."""
        lookup = ProfileLookup(profiles=profiles)
        estimate = lookup.lookup("A100-40GB", "vllm", "bf16", 4)
        assert estimate.source == "scaled"
        # 基准 H800 bf16 24000 × 0.8，没有同卡实测值可封顶
        assert estimate.profile.maximum_prefill_tokens_per_second == pytest.approx(
            24000 * 0.8
        )


def test_lookup_with_no_matching_profile_falls_back_to_conservative_default(
    unmatched_profiles,
):
    """回归: 没有一条画像匹配时走保守默认回退（source=default），不抛异常."""
    lookup = ProfileLookup(unmatched_profiles)
    result = lookup.lookup(
        gpu_type="H800-80GB", backend="vllm", precision="bf16", tp=4
    )
    assert result.source == "default"
    assert result.confidence == 0.3


def test_empty_profiles_rejected():
    """回归: 空画像列表在模型边界即被拒绝.

    空列表不会报错，却让每次查询都降级到保守默认，最终只表现为「无可行方案」，
    用户会去换池/加卡而不是补画像。
    """
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="profiles 不能为空"):
        ProfilesConfig(profiles=[])


def test_degradation_warning_none_when_every_lookup_is_exact(profiles):
    """回归: 全部精确命中时不应有汇总告警（正常路径保持安静）."""
    lookup = ProfileLookup(profiles=profiles)
    lookup.lookup("H800-80GB", "vllm", "fp8", 4)
    lookup.lookup("H800-80GB", "vllm", "bf16", 2)
    assert lookup.degraded_hits == 0
    assert lookup.degradation_warning() is None


def test_degradation_warning_aggregates_combinations(profiles):
    """回归: 多组合降级聚合成一条，给出缺口规模与待补示例.

    逐组合打 WARNING 时，示例场景首跑就会刷出十几行，且看不出该补哪几条画像；
    汇总里应给出组合数、涉及的 gpu/backend/precision 种类和示例。
    """
    lookup = ProfileLookup(profiles=profiles)
    for tp in (1, 2, 4, 8):
        # 同一种配置的 4 个 tp：无任何 sglang 画像 → 保守默认
        lookup.lookup("H800-80GB", "sglang", "fp8", tp)
    # 另一种配置的降级来源不同：跨 GPU 缩放
    lookup.lookup("L40S-48GB", "vllm", "bf16", 4)

    message = lookup.degradation_warning()
    assert message is not None
    assert "4 个组合" in message  # 保守默认 4 个
    assert "1 个组合" in message  # 跨 GPU 缩放 1 个
    assert "涉及 2 种 gpu/backend/precision" in message
    assert "H800-80GB/sglang/fp8" in message
    assert "L40S-48GB/vllm/bf16" in message


def test_degradation_warning_caps_samples(profiles):
    """回归: 汇总里示例条数有上限，不会因为缺很多画像而重新变成长日志."""
    lookup = ProfileLookup(profiles=profiles)
    for precision in ("fp8", "bf16", "int8", "int4"):
        lookup.lookup("H800-80GB", "sglang", precision, 4)

    message = lookup.degradation_warning()
    assert message is not None
    assert message.count("H800-80GB/sglang/") <= 3
