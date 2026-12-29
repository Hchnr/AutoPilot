"""Runtime backend adapters for local verification.

The planner is backend-agnostic, but ``verify`` must translate a
:class:`~autopilot.models.plan.DeploymentPlan` into the command line of a real
inference server. This module defines that contract and ships the adapters
the verifier can launch today:

- :class:`LlamaCppAdapter` — delegates to the existing ``llama-server``
  mapping in :mod:`autopilot.verifier.plan_mapper`.
- :class:`VllmAdapter` — maps plan knobs onto ``vllm serve`` and discloses
  every gap that vLLM cannot express instead of guessing a flag.

- :class:`SglangAdapter` — starts SGLang with a Python interpreter.

Every unsupported or approximated plan field must land in ``unmapped`` so the
verify report's "Unverified Assumptions" section stays honest.
"""

from __future__ import annotations

import sys
from abc import ABC, abstractmethod
from pathlib import Path
from typing import ClassVar

from autopilot.models.plan import DeploymentPlan
from autopilot.verifier.plan_mapper import (
    DEFAULT_CONTEXT_TOKENS,
    PlanMapping,
    VerifyError,
)
from autopilot.verifier.plan_mapper import (
    map_plan as map_llama_plan,
)

# vLLM --dtype accepts names, not the plan's short precision labels.
VLLM_DTYPE_MAP = {
    "bf16": "bfloat16",
    "fp16": "float16",
}
#: vLLM's --kv-cache-dtype accepts auto/fp8 (aliases vary slightly by
#: version; plan-level int8/int4 KV caching is not a vLLM CLI option).
VLLM_KV_DTYPE_MAP = {
    "auto": "auto",
    "fp8": "fp8",
}


class BackendAdapter(ABC):
    """Contract between one deployment backend and local verification.

    New runtimes (SGLang, TGI, TensorRT-LLM, ...) implement this interface and
    register an instance in ``_ADAPTERS``. The verifier only depends on this
    contract; it never branches on backend names itself.
    """

    #: Canonical name used in diagnostics and reports.
    name: ClassVar[str]
    #: Alternative plan backend names accepted by :meth:`matches`.
    aliases: ClassVar[frozenset[str]] = frozenset()
    #: Binary used when the CLI ``--binary`` option is not supplied.
    default_binary: ClassVar[str] = ""
    #: Human-readable label used in the verify report.
    launch_label: ClassVar[str] = ""
    #: Health/metrics HTTP endpoints exposed by the runtime.
    health_path: ClassVar[str] = "/health"
    metrics_path: ClassVar[str] = "/metrics"
    isolate_process_group: ClassVar[bool] = False
    #: Plan feature keys this runtime understands (``BackendSpec.features``).
    supported_features: ClassVar[frozenset[str]] = frozenset()

    @classmethod
    def matches(cls, backend: str) -> bool:
        key = backend.strip().lower()
        return key == cls.name.lower() or key in cls.aliases

    def supports_feature(self, feature: str) -> bool:
        return feature in self.supported_features

    def request_model(self, model_path: Path) -> str | None:
        """Return the model field required by this backend's chat API."""
        return None

    @abstractmethod
    def build_launch_spec(
        self,
        plan: DeploymentPlan,
        *,
        model_path: Path,
        port: int,
        ngl: int,
    ) -> PlanMapping:
        """Translate the plan into argv for the runtime's first replica.

        ``args`` excludes the binary itself so ``ServerHandle`` can launch
        ``[binary, *args]``. Per-replica ports are derived with
        :func:`autopilot.verifier.plan_mapper.args_for_port`.
        """


def _check_launchable(plan: DeploymentPlan, port: int) -> None:
    if plan.replicas < 1:
        raise VerifyError(f"plan has replicas={plan.replicas}; nothing to launch")
    if port + plan.replicas - 1 > 65535:
        raise VerifyError(
            f"plan needs {plan.replicas} replicas starting at port {port}, which"
            " overruns the valid port range; choose a lower --port"
        )


class LlamaCppAdapter(BackendAdapter):
    """Existing local llama-server mapping behind the adapter contract."""

    name = "llama.cpp"
    aliases = frozenset({"llamacpp", "llama_cpp"})
    default_binary = "llama-server"
    launch_label = "llama-server"
    supported_features = frozenset({"prefix_cache", "chunked_prefill"})

    def build_launch_spec(
        self,
        plan: DeploymentPlan,
        *,
        model_path: Path,
        port: int,
        ngl: int,
    ) -> PlanMapping:
        return map_llama_plan(plan, model_path=model_path, port=port, ngl=ngl)


class VllmAdapter(BackendAdapter):
    """Map :class:`DeploymentPlan` onto a ``vllm serve`` invocation."""

    name = "vllm"
    aliases = frozenset({"vllm"})
    default_binary = "vllm"
    launch_label = "vllm"
    supported_features = frozenset({"prefix_cache", "chunked_prefill"})

    def build_launch_spec(
        self,
        plan: DeploymentPlan,
        *,
        model_path: Path,
        port: int,
        ngl: int,
    ) -> PlanMapping:
        _check_launchable(plan, port)
        unmapped: list[tuple[str, str]] = []

        context = plan.kv_sizing_context_tokens or DEFAULT_CONTEXT_TOKENS
        if plan.kv_sizing_context_tokens is None:
            unmapped.append(
                (
                    "context length",
                    f"plan carries no kv_sizing_context_tokens (old artifact);"
                    f" defaulting to {DEFAULT_CONTEXT_TOKENS}",
                )
            )

        args = [
            "serve",
            str(model_path),
            "--host", "127.0.0.1",
            "--port", str(port),
            "--tensor-parallel-size", str(plan.tensor_parallel),
            "--pipeline-parallel-size", str(plan.pipeline_parallel),
            "--max-num-seqs", str(plan.max_num_seqs),
            "--max-num-batched-tokens", str(plan.max_num_batched_tokens),
            "--max-model-len", str(context),
        ]

        if plan.precision in VLLM_DTYPE_MAP:
            args += ["--dtype", VLLM_DTYPE_MAP[plan.precision]]
        elif plan.precision == "fp8":
            # vLLM expresses FP8 weights/activations through quantization on
            # top of --dtype auto (it has no --dtype=float8 CLI value).
            args += ["--dtype", "auto", "--quantization", "fp8"]
            unmapped.append(
                (
                    "precision",
                    "vLLM has no --dtype float8; mapped fp8 to --quantization fp8"
                    " with --dtype auto, which requires an FP8-capable GPU/runtime"
                    " and a vLLM version that supports dynamic FP8 quantization",
                )
            )
        else:
            args += ["--dtype", "auto"]
            unmapped.append(
                (
                    "precision",
                    f"vLLM has no generic --quantization {plan.precision} flag;"
                    f" precision {plan.precision} requires a checkpoint quantized to"
                    " that format (e.g. AWQ/GPTQ) and its matching --quantization"
                    " option, so the run uses --dtype auto",
                )
            )

        if plan.kv_cache_dtype in VLLM_KV_DTYPE_MAP:
            args += ["--kv-cache-dtype", VLLM_KV_DTYPE_MAP[plan.kv_cache_dtype]]
        else:
            args += ["--kv-cache-dtype", "auto"]
            unmapped.append(
                (
                    "kv_cache_dtype",
                    f"vLLM's --kv-cache-dtype supports auto/fp8; running auto"
                    f" instead of {plan.kv_cache_dtype}",
                )
            )

        if plan.enable_prefix_cache:
            args.append("--enable-prefix-caching")
        else:
            unmapped.append(
                (
                    "enable_prefix_cache",
                    "vLLM may enable prefix caching by default depending on its"
                    " version and has no stable disable flag across supported"
                    " versions; the plan turning prefix cache off cannot be"
                    " guaranteed",
                )
            )
        if plan.enable_chunked_prefill:
            args.append("--enable-chunked-prefill")
        else:
            unmapped.append(
                (
                    "enable_chunked_prefill",
                    "vLLM may enable chunked prefill by default on newer versions"
                    " and has no stable disable flag across supported versions;"
                    " the plan turning chunked prefill off cannot be guaranteed",
                )
            )

        unmapped.append(
            (
                "prefill_chunk_size",
                "vLLM bounds prefill chunks through --max-num-batched-tokens"
                f" ({plan.max_num_batched_tokens}); plan's prefill_chunk_size="
                f"{plan.prefill_chunk_size} has no separate flag",
            )
        )
        unmapped.append(
            (
                "gpu_memory_utilization / gpu_pool",
                "local vllm serve uses vLLM's default GPU memory utilization on"
                " this single host; GPU pool placement is not modeled",
            )
        )
        if plan.replicas > 1:
            unmapped.append(
                (
                    "replicas",
                    f"all {plan.replicas} replicas are separate vllm serve processes"
                    f" on this one host (ports {port}..{port + plan.replicas - 1}),"
                    " sharing its devices/memory; aggregate throughput is measured,"
                    " not extrapolated",
                )
            )
        if ngl:
            unmapped.append(
                (
                    "ngl",
                    f"vLLM manages GPU residency automatically; --ngl={ngl} is"
                    " llama.cpp-specific and is ignored",
                )
            )
        return PlanMapping(args=args, unmapped=unmapped, context_tokens=context)


class SglangAdapter(BackendAdapter):
    """Map a single-host plan onto the SGLang Python server entry point.

    Flags are compatible with SGLang 0.4.6. Multiple local replicas share
    visible devices. PP is rejected because that version lacks a PP flag.
    """

    name = "sglang"
    default_binary = sys.executable
    launch_label = "sglang"
    isolate_process_group = True
    supported_features = frozenset({"prefix_cache", "chunked_prefill"})

    def request_model(self, model_path: Path) -> str | None:
        # SGLang 0.4.6's OpenAI request schema requires this field, and the
        # default served model name is the configured model path.
        return str(model_path)

    def build_launch_spec(
        self,
        plan: DeploymentPlan,
        *,
        model_path: Path,
        port: int,
        ngl: int,
    ) -> PlanMapping:
        _check_launchable(plan, port)
        if plan.pipeline_parallel != 1:
            raise VerifyError(
                "SGLang verification currently requires pipeline_parallel=1; "
                "pipeline parallel flags differ across supported versions"
            )

        unmapped: list[tuple[str, str]] = []
        context = plan.kv_sizing_context_tokens or DEFAULT_CONTEXT_TOKENS
        if plan.kv_sizing_context_tokens is None:
            unmapped.append((
                "context length",
                f"plan has no kv_sizing_context_tokens; using {DEFAULT_CONTEXT_TOKENS}",
            ))
        args = [
            "-m", "sglang.launch_server",
            "--model-path", str(model_path),
            "--host", "127.0.0.1",
            "--port", str(port),
            "--tensor-parallel-size", str(plan.tensor_parallel),
            "--max-running-requests", str(plan.max_num_seqs),
            "--max-prefill-tokens", str(plan.max_num_batched_tokens),
            "--context-length", str(context),
            "--enable-metrics",
        ]
        unmapped.append((
            "max_num_batched_tokens",
            "SGLang max-prefill-tokens bounds a prefill batch and may be raised "
            "to context length; it is not equivalent to the plan's total batch budget.",
        ))

        if plan.precision in ("bf16", "fp16"):
            args += ["--dtype", VLLM_DTYPE_MAP[plan.precision]]
        elif plan.precision == "fp8":
            args += ["--dtype", "auto", "--quantization", "fp8"]
            unmapped.append((
                "precision",
                "FP8 uses --quantization fp8 with dtype auto; this depends on "
                "the checkpoint, SGLang version and accelerator.",
            ))
        else:
            args += ["--dtype", "auto"]
            unmapped.append((
                "precision",
                f"Plan precision {plan.precision} requires a compatible quantized "
                "checkpoint and runtime-specific quantization settings; dtype auto is used.",
            ))

        if plan.kv_cache_dtype == "fp8":
            args += ["--kv-cache-dtype", "fp8_e4m3"]
            unmapped.append((
                "kv_cache_dtype",
                "The generic fp8 plan dtype maps to fp8_e4m3; check hardware "
                "support and KV scaling factors for this runtime and checkpoint.",
            ))
        elif plan.kv_cache_dtype == "auto":
            args += ["--kv-cache-dtype", "auto"]
        else:
            args += ["--kv-cache-dtype", "auto"]
            unmapped.append((
                "kv_cache_dtype",
                f"SGLang 0.4.6 has no generic {plan.kv_cache_dtype} KV flag; "
                "using auto instead.",
            ))
        if not plan.enable_prefix_cache:
            args.append("--disable-radix-cache")
        args += [
            "--chunked-prefill-size",
            str(plan.prefill_chunk_size if plan.enable_chunked_prefill else -1),
        ]
        unmapped.append((
            "gpu_memory_utilization / gpu_pool",
            "SGLang uses its own device memory allocation and visible devices; "
            "the plan's pool placement is not applied.",
        ))
        if plan.replicas > 1:
            unmapped.append((
                "replicas",
                f"{plan.replicas} local SGLang processes share visible devices "
                "and memory; contention is not modeled by the planner.",
            ))
        if ngl:
            unmapped.append((
                "ngl", f"--ngl={ngl} applies to llama.cpp and is ignored by SGLang.",
            ))
        return PlanMapping(args=args, unmapped=unmapped, context_tokens=context)


_ADAPTERS: tuple[BackendAdapter, ...] = (
    LlamaCppAdapter(), VllmAdapter(), SglangAdapter()
)


def get_backend_adapter(backend: str) -> BackendAdapter:
    """Return the adapter registered for a plan's backend name."""
    for adapter in _ADAPTERS:
        if adapter.matches(backend):
            return adapter
    supported = ", ".join(adapter.name for adapter in _ADAPTERS)
    raise VerifyError(
        f"local verification does not support backend {backend!r} yet;"
        f" supported backends: {supported}. The planner is backend-agnostic;"
        " add a BackendAdapter for this runtime first"
    )


def supported_backends() -> tuple[str, ...]:
    """Canonical names of backends the verifier can launch."""
    return tuple(adapter.name for adapter in _ADAPTERS)
