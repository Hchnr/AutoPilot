"""Backend adapter contract and vLLM launch-argument mapping tests."""

from pathlib import Path

import pytest

from autopilot.models.plan import DeploymentPlan
from autopilot.verifier.backend_adapter import (
    LlamaCppAdapter,
    SglangAdapter,
    VllmAdapter,
    get_backend_adapter,
    supported_backends,
)
from autopilot.verifier.plan_mapper import VerifyError, args_for_port


def _plan(**overrides) -> DeploymentPlan:
    data = dict(
        gpu_pool="h800-pool",
        gpu_type="H800-80GB",
        backend="vllm",
        replicas=1,
        tensor_parallel=1,
        pipeline_parallel=1,
        precision="bf16",
        kv_cache_dtype="fp8",
        max_num_seqs=16,
        max_num_batched_tokens=4096,
        enable_prefix_cache=True,
        enable_chunked_prefill=True,
        prefill_chunk_size=1024,
        kv_sizing_context_tokens=8192,
    )
    data.update(overrides)
    return DeploymentPlan(**data)


def _args_dict(args: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for i, arg in enumerate(args):
        if arg.startswith("--") and i + 1 < len(args):
            nxt = args[i + 1]
            if not nxt.startswith("--"):
                out[arg] = nxt
    return out


class TestAdapterRegistry:
    def test_resolves_both_adapters_and_aliases(self):
        assert isinstance(get_backend_adapter("vllm"), VllmAdapter)
        assert isinstance(get_backend_adapter("VLLM"), VllmAdapter)
        assert isinstance(get_backend_adapter("llama.cpp"), LlamaCppAdapter)
        assert isinstance(get_backend_adapter("llamacpp"), LlamaCppAdapter)
        assert isinstance(get_backend_adapter("llama_cpp"), LlamaCppAdapter)
        assert isinstance(get_backend_adapter("SGLANG"), SglangAdapter)
        assert supported_backends() == ("llama.cpp", "vllm", "sglang")

    def test_unknown_backend_lists_supported_ones(self):
        with pytest.raises(VerifyError, match="does not support backend 'trtllm'") as exc:
            get_backend_adapter("trtllm")
        assert "llama.cpp, vllm, sglang" in str(exc.value)

    def test_adapter_metadata_and_features(self):
        vllm = VllmAdapter()
        assert vllm.default_binary == "vllm"
        assert vllm.launch_label == "vllm"
        assert vllm.health_path == "/health"
        assert vllm.metrics_path == "/metrics"
        assert vllm.supports_feature("prefix_cache")
        assert vllm.supports_feature("chunked_prefill")
        assert not vllm.supports_feature("disaggregated_serving")
        assert LlamaCppAdapter().default_binary == "llama-server"


class TestVllmLaunchMapping:
    def test_argv_carries_the_plan_knobs(self, tmp_path):
        model = tmp_path / "model"
        mapping = VllmAdapter().build_launch_spec(
            _plan(tensor_parallel=2, pipeline_parallel=2),
            model_path=model,
            port=8089,
            ngl=0,
        )
        args = mapping.args
        assert args[:2] == ["serve", str(model)]
        flags = _args_dict(args)
        assert flags["--host"] == "127.0.0.1"
        assert flags["--port"] == "8089"
        assert flags["--tensor-parallel-size"] == "2"
        assert flags["--pipeline-parallel-size"] == "2"
        assert flags["--max-num-seqs"] == "16"
        assert flags["--max-num-batched-tokens"] == "4096"
        assert flags["--max-model-len"] == "8192"
        assert flags["--dtype"] == "bfloat16"
        assert flags["--kv-cache-dtype"] == "fp8"
        assert "--enable-prefix-caching" in args
        assert "--enable-chunked-prefill" in args
        assert mapping.context_tokens == 8192
        unmapped = dict(mapping.unmapped)
        assert "precision" not in unmapped
        assert "kv_cache_dtype" not in unmapped
        assert "prefill_chunk_size" in unmapped
        assert "gpu_memory_utilization / gpu_pool" in unmapped
        assert "replicas" not in unmapped  # replicas=1

    def test_fp8_precision_uses_quantization_and_discloses(self, tmp_path):
        mapping = VllmAdapter().build_launch_spec(
            _plan(precision="fp8"), model_path=tmp_path / "model", port=1, ngl=0
        )
        flags = _args_dict(mapping.args)
        assert flags["--dtype"] == "auto"
        assert flags["--quantization"] == "fp8"
        assert "precision" in dict(mapping.unmapped)

    def test_quantized_precision_without_generic_flag_discloses(self, tmp_path):
        mapping = VllmAdapter().build_launch_spec(
            _plan(precision="int4", kv_cache_dtype="int8"),
            model_path=tmp_path / "model",
            port=1,
            ngl=0,
        )
        flags = _args_dict(mapping.args)
        assert flags["--dtype"] == "auto"
        assert "--quantization" not in flags
        assert flags["--kv-cache-dtype"] == "auto"
        unmapped = dict(mapping.unmapped)
        assert "int4" in unmapped["precision"]
        assert "int8" in unmapped["kv_cache_dtype"]

    def test_disabled_features_and_unmapped_options_disclosed(self, tmp_path):
        mapping = VllmAdapter().build_launch_spec(
            _plan(
                enable_prefix_cache=False,
                enable_chunked_prefill=False,
                kv_sizing_context_tokens=None,
                replicas=2,
            ),
            model_path=tmp_path / "model",
            port=8089,
            ngl=12,
        )
        args = mapping.args
        assert "--enable-prefix-caching" not in args
        assert "--enable-chunked-prefill" not in args
        unmapped = dict(mapping.unmapped)
        assert {"enable_prefix_cache", "enable_chunked_prefill", "context length", "ngl", "replicas"} <= set(
            unmapped
        )
        assert "2 replicas are separate vllm serve processes" in unmapped["replicas"]
        assert mapping.context_tokens == 4096
        assert _args_dict(args)["--max-model-len"] == "4096"

    def test_args_for_port_rewrites_vllm_argv(self, tmp_path):
        mapping = VllmAdapter().build_launch_spec(
            _plan(), model_path=tmp_path / "model", port=8089, ngl=0
        )
        rewritten = args_for_port(mapping.args, 8091)
        assert _args_dict(rewritten)["--port"] == "8091"
        assert _args_dict(mapping.args)["--port"] == "8089"

    @pytest.mark.parametrize(
        ("overrides", "match"),
        [
            ({"replicas": 0}, "nothing to launch"),
            ({"replicas": 3}, "overruns the valid port range"),
        ],
    )
    def test_invalid_launch_plans_rejected(self, tmp_path, overrides, match):
        with pytest.raises(VerifyError, match=match):
            VllmAdapter().build_launch_spec(
                _plan(**overrides), model_path=tmp_path / "model", port=65535, ngl=0
            )

    def test_llama_adapter_still_delegates_validation(self, tmp_path):
        with pytest.raises(VerifyError, match="no tensor/pipeline parallelism"):
            LlamaCppAdapter().build_launch_spec(
                _plan(backend="llama.cpp", tensor_parallel=2),
                model_path=Path(tmp_path / "m.gguf"),
                port=1,
                ngl=0,
            )


class TestSglangLaunchMapping:
    def test_maps_supported_flags_and_discloses_approximations(self, tmp_path):
        mapping = SglangAdapter().build_launch_spec(
            _plan(backend="sglang", tensor_parallel=2),
            model_path=tmp_path / "model", port=8089, ngl=4,
        )
        assert mapping.args[:2] == ["-m", "sglang.launch_server"]
        flags = _args_dict(mapping.args)
        assert flags["--model-path"] == str(tmp_path / "model")
        assert flags["--tensor-parallel-size"] == "2"
        assert flags["--context-length"] == "8192"
        assert flags["--max-running-requests"] == "16"
        assert flags["--max-prefill-tokens"] == "4096"
        assert flags["--chunked-prefill-size"] == "1024"
        assert flags["--dtype"] == "bfloat16"
        assert flags["--kv-cache-dtype"] == "fp8_e4m3"
        assert "--enable-metrics" in mapping.args
        assert {"kv_cache_dtype", "max_num_batched_tokens", "ngl"} <= set(dict(mapping.unmapped))
        assert _args_dict(args_for_port(mapping.args, 8090))["--port"] == "8090"

    def test_disables_features_and_reports_unmapped_precision(self, tmp_path):
        mapping = SglangAdapter().build_launch_spec(
            _plan(backend="sglang", precision="int4", kv_cache_dtype="int4",
                  enable_prefix_cache=False, enable_chunked_prefill=False,
                  kv_sizing_context_tokens=None),
            model_path=tmp_path / "model", port=1, ngl=0,
        )
        assert "--disable-radix-cache" in mapping.args
        flags = _args_dict(mapping.args)
        assert flags["--chunked-prefill-size"] == "-1"
        assert flags["--dtype"] == "auto"
        assert flags["--kv-cache-dtype"] == "auto"
        assert {"precision", "kv_cache_dtype", "context length"} <= set(dict(mapping.unmapped))

    def test_rejects_unmapped_pipeline_parallelism_and_bad_ports(self, tmp_path):
        with pytest.raises(VerifyError, match="pipeline_parallel=1"):
            SglangAdapter().build_launch_spec(
                _plan(backend="sglang", pipeline_parallel=2),
                model_path=tmp_path / "model", port=8089, ngl=0,
            )
        with pytest.raises(VerifyError, match="overruns"):
            SglangAdapter().build_launch_spec(
                _plan(backend="sglang", replicas=2),
                model_path=tmp_path / "model", port=65535, ngl=0,
            )
