"""Translate a deployment plan into llama-server arguments.

The mapping is deliberately minimal and every gap is disclosed instead of
guessed: llama.cpp has no tensor/pipeline parallelism, no GPU-pool
placement, and its KV-cache dtypes are gguf quantization formats, not
vLLM-style dtype names. Anything the plan asks for that llama-server
cannot express comes back in ``unmapped`` and lands in the verify
report's "Unverified Assumptions" section — the report reader must be
able to tell exactly which plan decisions this local run did and did not
exercise.
"""

from pathlib import Path

from pydantic import BaseModel

from autopilot.models.plan import DeploymentPlan

#: Backends this verifier can actually launch. Matching is on the plan's
#: backend name; anything else is rejected with an explicit error rather
#: than silently launching a server whose behavior has nothing to do with
#: the plan.
SUPPORTED_BACKENDS = {"llama.cpp", "llamacpp", "llama_cpp"}

# plan kv_cache_dtype -> llama-server --cache-type-k/--cache-type-v value.
KV_DTYPE_MAP = {
    "auto": "f16",
    "bf16": "f16",
    "fp16": "f16",
    "int8": "q8_0",
    "int4": "q4_0",
}

DEFAULT_CONTEXT_TOKENS = 4096


class VerifyError(RuntimeError):
    """The plan cannot be verified locally as written."""


class PlanMapping(BaseModel):
    """Result of translating a plan into a llama-server command."""

    # argv for the llama-server binary, excluding the binary itself.
    args: list[str]
    # (plan field, why it could not be mapped) — shown as unverified assumptions.
    unmapped: list[tuple[str, str]]
    # Context length actually granted to the server.
    context_tokens: int


def map_plan(plan: DeploymentPlan, *, model_path: Path, port: int, ngl: int) -> PlanMapping:
    """Build the llama-server argv for a single-replica plan.

    Raises :class:`VerifyError` for plans whose core decisions llama.cpp
    cannot exercise at all (other backends, multiple replicas, TP/PP > 1):
    verifying those locally would measure a configuration the plan never
    proposed, which is worse than not verifying.
    """
    backend = plan.backend.lower()
    if backend not in SUPPORTED_BACKENDS:
        raise VerifyError(
            f"local verification only supports llama.cpp plans, this plan declares"
            f" backend {plan.backend!r}. The planner is backend-agnostic, but the"
            " launcher here is llama-server; verify plans produced from a"
            " backends.yaml that declares llama.cpp"
        )
    if plan.replicas != 1:
        raise VerifyError(
            f"llama-server is a single process: this plan has replicas={plan.replicas},"
            " local verification measures one replica. Generate a plan with one"
            " replica (or verify a single replica of a multi-replica plan) —"
            " multi-replica throughput cannot be extrapolated from one process"
        )
    unmapped: list[tuple[str, str]] = []
    if plan.tensor_parallel != 1 or plan.pipeline_parallel != 1:
        raise VerifyError(
            f"llama.cpp has no tensor/pipeline parallelism: plan asks for"
            f" tp={plan.tensor_parallel}, pp={plan.pipeline_parallel}. llama-server"
            " uses the devices visible to it as a whole; generate a llama.cpp plan"
            " with tp=pp=1"
        )

    if plan.kv_cache_dtype in KV_DTYPE_MAP:
        kv_dtype = KV_DTYPE_MAP[plan.kv_cache_dtype]
        if plan.kv_cache_dtype == "auto":
            unmapped.append(
                (
                    "kv_cache_dtype",
                    "plan says auto (follow the weight precision); llama.cpp's default"
                    " KV cache is f16 regardless of weight quantization — verified with"
                    " f16 KV",
                )
            )
    else:  # fp8: no llama.cpp equivalent, nearest is f16
        kv_dtype = "f16"
        unmapped.append(
            (
                "kv_cache_dtype",
                f"llama.cpp has no fp8 KV cache; running with {kv_dtype} instead of"
                f" {plan.kv_cache_dtype}",
            )
        )

    # KV sizing: the planner reserves KV for the trace's P99 context. Serve at
    # least that, so the verified configuration holds the planned working set.
    context = plan.kv_sizing_context_tokens or DEFAULT_CONTEXT_TOKENS
    if plan.kv_sizing_context_tokens is None:
        unmapped.append(
            (
                "context length",
                f"plan carries no kv_sizing_context_tokens (old artifact); defaulting"
                f" to {DEFAULT_CONTEXT_TOKENS}",
            )
        )

    # precision: the planner reasons about bf16/fp8 weights, but the actual
    # weight fidelity is whatever quantization the gguf file carries — the
    # user must supply a file matching the plan's intent, so it is disclosed,
    # not mapped.
    unmapped.append(
        (
            "precision",
            f"weights come from the gguf you pass; ensure its quantization matches"
            f" the plan's precision ({plan.precision})",
        )
    )
    if not plan.enable_prefix_cache:
        unmapped.append(
            (
                "enable_prefix_cache",
                "llama-server reuses KV prefixes by default and has no switch to"
                " disable it; the plan turning prefix cache off cannot be honored",
            )
        )
    if not plan.enable_chunked_prefill:
        unmapped.append(
            (
                "enable_chunked_prefill",
                "llama-server always processes prompts in ubatches; there is no"
                " switch to disable chunking",
            )
        )
    unmapped.append(
        (
            "gpu_memory_utilization / gpu_pool",
            "llama-server manages its own device memory (all visible devices via"
            " -ngl); pool placement is meaningless on a single local host",
        )
    )

    args = [
        "--host", "127.0.0.1",
        "--port", str(port),
        "--model", str(model_path),
        "--ctx-size", str(context),
        "--parallel", str(plan.max_num_seqs),
        "--batch-size", str(plan.max_num_batched_tokens),
        "--ubatch-size", str(plan.prefill_chunk_size),
        "--cache-type-k", kv_dtype,
        "--cache-type-v", kv_dtype,
        "--n-gpu-layers", str(ngl),
        "--metrics",
    ]
    return PlanMapping(args=args, unmapped=unmapped, context_tokens=context)
