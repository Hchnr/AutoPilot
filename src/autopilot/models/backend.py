"""推理后端能力定义."""

from pydantic import ConfigDict, field_validator

from autopilot.models.base import StrictInputModel

# 权重精度与 KV cache dtype 的合法取值（单一来源，供模型/后端/部署方案共用）。
# 未知取值（如拼写错误 "f8"、"int-4"）会让显存估算静默回退到 2 字节、质量惩罚
# 与 KV 切换判断失真，因此统一在加载边界拒绝，避免各处重复定义导致漂移。
VALID_PRECISIONS = {"bf16", "fp16", "fp8", "int8", "int4"}
# auto 表示跟随权重精度，故比 precision 多一个取值
VALID_KV_CACHE_DTYPES = {"auto", "bf16", "fp16", "fp8", "int8", "int4"}
# features 里被候选生成器真正读取的键（单一来源）。拼写偏差（如 "prefix_cach"）
# 会让 .get(key, False) 静默返回 False，即「用户以为开了、方案里关闭」；
# 声明了但没人读的键（如 cuda_graph）同样是空承诺，故两者都在加载期拒绝。
SUPPORTED_BACKEND_FEATURES = {"prefix_cache", "chunked_prefill"}


class BackendSpec(StrictInputModel):
    """单个推理后端的能力声明.

    禁止未知字段：字段名拼写偏差（如 ``tp_value``）会被静默忽略并回退到
    默认值（如 ``supported_kv_cache_dtypes`` 回退 ``["auto"]``），
    导致候选搜索空间被悄悄收窄却不报错。
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    # 版本下限只是声明：AutoPilot 不检查实际部署的后端版本，因此不提供默认值
    # （曾默认 ">=0.1.0"，等于替用户凭空声明了一个版本），声明后在 plan 报告的
    # Unverified Assumptions 中如实披露「未校验」。
    version: str | None = None
    supported_precisions: list[str]
    supported_kv_cache_dtypes: list[str] = ["auto"]
    tp_values: list[int]
    pp_values: list[int]
    features: dict[str, bool] = {}
    # 保留字段：仅作文档化声明，当前代码不解析具体表达式（例如
    # "tp * pp <= gpu_count" 实际由候选生成器硬编码实现）
    constraints: list[str] = []

    @field_validator("tp_values", "pp_values")
    @classmethod
    def validate_positive_parallelism(cls, v: list[int]) -> list[int]:
        """TP/PP 必须为正整数：候选生成器会据此做整除/取模，0 会导致除零."""
        if not v:
            raise ValueError("TP/PP 取值列表不能为空")
        for x in v:
            if x < 1:
                raise ValueError(f"TP/PP 取值必须 >= 1，实际: {x}")
        dupes = sorted({x for x in v if v.count(x) > 1})
        if dupes:
            raise ValueError(
                f"TP/PP 取值列表不能重复，重复: {dupes}"
                "（重复项会生成完全相同的候选，挤占备选方案名额）"
            )
        return v

    @field_validator("supported_precisions")
    @classmethod
    def validate_non_empty_precisions(cls, v: list[str]) -> list[str]:
        """精度必须为已知取值.

        候选生成器取「模型精度 ∩ 后端精度」：后端精度拼写偏差（如 ``FP8``）
        会让交集为空，从而静默丢弃所有对应候选（甚至完全无方案），
        故在加载边界拒绝未知取值。
        """
        if not v:
            raise ValueError("supported_precisions 不能为空")
        for p in v:
            if p not in VALID_PRECISIONS:
                raise ValueError(
                    f"不支持的精度: {p}, 可选: {VALID_PRECISIONS}"
                )
        dupes = sorted({p for p in v if v.count(p) > 1})
        if dupes:
            raise ValueError(
                f"supported_precisions 不能重复，重复: {dupes}"
                "（重复项会生成完全相同的候选，挤占备选方案名额）"
            )
        return v

    @field_validator("features")
    @classmethod
    def validate_features(cls, v: dict[str, bool]) -> dict[str, bool]:
        """features 只接受候选生成器真正读取的键.

        候选生成器用 ``features.get("prefix_cache", False)`` 判定能力，所以拼写
        偏差（``prefix_cach``）会被静默当成「不支持」，方案里凭空去掉前缀缓存；
        而从未被读取的键（``cuda_graph``、``in_flight_batching``）让人以为这些
        能力已被计入估算。两种情况都只在加载期报错才不会误导。
        """
        unknown = sorted(set(v) - SUPPORTED_BACKEND_FEATURES)
        if unknown:
            raise ValueError(
                f"不支持的 feature: {unknown}, 可选: {sorted(SUPPORTED_BACKEND_FEATURES)}"
                "（features 只允许候选生成器会读取的键，拼写偏差会静默关闭该能力，"
                "未被读取的键则是空承诺）"
            )
        return v

    @field_validator("supported_kv_cache_dtypes")
    @classmethod
    def validate_kv_cache_dtypes(cls, v: list[str]) -> list[str]:
        """KV dtype 必须为已知取值，否则显存估算与质量惩罚会静默失效."""
        if not v:
            raise ValueError("supported_kv_cache_dtypes 不能为空")
        for d in v:
            if d not in VALID_KV_CACHE_DTYPES:
                raise ValueError(
                    f"不支持的 KV cache dtype: {d}, 可选: {VALID_KV_CACHE_DTYPES}"
                )
        dupes = sorted({d for d in v if v.count(d) > 1})
        if dupes:
            raise ValueError(
                f"supported_kv_cache_dtypes 不能重复，重复: {dupes}"
                "（重复项会生成完全相同的候选，挤占备选方案名额）"
            )
        return v


class BackendsConfig(StrictInputModel):
    """所有后端配置.

    禁止未知顶层字段：顶层键拼写偏差（如把 ``backends`` 写成 ``backend``）会让
    配置被静默忽略、得到空后端集合，最终报出「无法生成任何可行部署方案」这类
    与实际原因无关的错误。这里在加载边界直接拒绝。
    """

    model_config = ConfigDict(extra="forbid")

    backends: dict[str, BackendSpec]

    @classmethod
    def from_dict(cls, data: dict) -> "BackendsConfig":
        """从 YAML dict 构建，自动为每个 backend 注入 name 字段.

        结构非法时抛出清晰的 ``ValueError``：

        - 顶层含未知键（如 ``backend`` 拼写偏差）或缺少 ``backends``
        - ``backends`` 非映射，或某个后端配置非映射（如 ``vllm:`` 留空）
        - ``backends`` 为空（无后端可选，下游必然无法生成方案）
        - 某个后端配置里显式写的 ``name`` 与映射键不一致（名称取自映射键，
          显式 ``name`` 会被静默忽略）

        此前这些情况会以裸 ``AttributeError``/``TypeError`` 崩溃或静默产生空
        后端集合，导致真实使用打印 traceback 或与原因无关的错误。
        """
        unknown = sorted(str(k) for k in set(data) - {"backends"})
        if unknown:
            raise ValueError(
                f"含未知顶层字段: {unknown}，仅支持 ['backends']"
                "（请检查是否把 backends 拼写错误）"
            )
        raw = data.get("backends")
        if raw is None:
            raise ValueError("缺少 'backends' 字段")
        if not isinstance(raw, dict):
            raise ValueError(
                f"backends 应为「名称 -> 后端配置」的映射(dict)，"
                f"实际 {type(raw).__name__}"
            )
        if not raw:
            raise ValueError("backends 为空，至少需要声明一个推理后端")
        backends = {}
        for name, spec in raw.items():
            if not isinstance(spec, dict):
                raise ValueError(
                    f"backend {name!r} 的配置应为映射(dict)，"
                    f"实际 {type(spec).__name__}"
                )
            # YAML 的 ``1:`` / ``true:`` 会被解析为非字符串键；``BackendSpec(**spec)``
            # 遇到非字符串关键字会直接抛 TypeError（"keywords must be strings"），
            # CLI 只捕获 RuntimeError/ValueError，会向用户泄漏裸 traceback，故在此拒绝。
            non_str_keys = [k for k in spec if not isinstance(k, str)]
            if non_str_keys:
                raise ValueError(
                    f"backend {name!r} 的配置含非字符串字段名: "
                    f"{sorted(repr(k) for k in non_str_keys)}"
                    "（YAML 中如 1:、true: 会解析为非字符串键，请检查缩进或改写为字符串键）"
                )
            # 方案里的 backend 名称取自映射键；若 spec 又显式写了不同的 name，
            # 旧实现用 ``{**spec, "name": name}`` 把它静默覆盖掉，用户以为生效的
            # 后端名会被无声忽略（与本文件「禁止静默忽略」的取向矛盾），故在加载边界拒绝。
            declared = spec.get("name")
            if declared is not None and declared != name:
                raise ValueError(
                    f"backend {name!r} 的配置里声明了 name={declared!r}，"
                    "与映射键不一致；部署方案里的 backend 名称取自映射键，"
                    "显式 name 会被忽略。请删除 name，或改为与映射键一致"
                )
            backends[name] = BackendSpec(**{**spec, "name": name})
        return cls(backends=backends)
