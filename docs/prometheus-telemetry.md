# Collecting telemetry from Prometheus

The `collect-prometheus` command queries a Prometheus server and writes
reconcile-compatible JSONL for completed windows. Provide PromQL expressions for
the metrics exposed by your gateway, inference server and GPU exporter. Confirm
the metric names, labels and units for your deployed versions before using the
results. [vLLM v0.20 metric definitions](https://docs.vllm.ai/en/v0.20.0/design/metrics/)
describe TTFT, inter-token latency, waiting requests and KV utilization.

Each expression must select **one service and one model**. Metric expressions
return a single instant vector value, and source-quality expressions return the
oldest raw source timestamp and minimum source scrape count across the selected
series. The collector rejects empty, non-finite, multi-series, stale and
under-sampled results. A complete collection is required even for a zero value.
The `[{{window}}]` placeholder is replaced with the configured window length.

The following is a starting configuration for a deployment where Prometheus
scrapes a gateway `http_requests_total`, vLLM and DCGM. Replace every selector
and map `oom_count` and `error_rate` to actual instrumentation. This example
uses `my_service_oom_total` for a service-specific OOM counter that must be
provided separately. Ensure all selected services exist in the deployment and
check the metric definitions in that runtime version.

```yaml
url: http://localhost:9090
window_seconds: 300
windows: 5
max_source_age_seconds: 60
min_source_samples: 2
min_latency_samples: 20
timeout_seconds: 10
# Optional: read a bearer token from the environment, never put it in the URL.
# bearer_token_env: PROMETHEUS_TOKEN
queries:
  request_rate:
    value: 'sum(rate(http_requests_total{job="gateway"}[{{window}}]))'
    source_timestamp: 'min(timestamp(http_requests_total{job="gateway"}))'
    source_samples: 'min(count_over_time(http_requests_total{job="gateway"}[{{window}}]))'
  queue_depth:
    value: 'sum(vllm:num_requests_waiting{job="vllm",model_name="my-model"})'
    source_timestamp: 'min(timestamp(vllm:num_requests_waiting{job="vllm",model_name="my-model"}))'
    source_samples: 'min(count_over_time(vllm:num_requests_waiting{job="vllm",model_name="my-model"}[{{window}}]))'
  gpu_utilization:
    value: 'avg(DCGM_FI_DEV_GPU_UTIL{job="dcgm",deployment="my-model"}) / 100'
    source_timestamp: 'min(timestamp(DCGM_FI_DEV_GPU_UTIL{job="dcgm",deployment="my-model"}))'
    source_samples: 'min(count_over_time(DCGM_FI_DEV_GPU_UTIL{job="dcgm",deployment="my-model"}[{{window}}]))'
  kv_cache_utilization:
    value: 'max(vllm:kv_cache_usage_perc{job="vllm",model_name="my-model"})'
    source_timestamp: 'min(timestamp(vllm:kv_cache_usage_perc{job="vllm",model_name="my-model"}))'
    source_samples: 'min(count_over_time(vllm:kv_cache_usage_perc{job="vllm",model_name="my-model"}[{{window}}]))'
  oom_count:
    value: 'ceil(sum(increase(my_service_oom_total{job="vllm"}[{{window}}])))'
    source_timestamp: 'min(timestamp(my_service_oom_total{job="vllm"}))'
    source_samples: 'min(count_over_time(my_service_oom_total{job="vllm"}[{{window}}]))'
  error_rate:
    value: 'sum(rate(http_requests_total{job="gateway",status=~"5.."}[{{window}}])) / clamp_min(sum(rate(http_requests_total{job="gateway"}[{{window}}])), 0.000001)'
    source_timestamp: 'min(timestamp(http_requests_total{job="gateway"}))'
    source_samples: 'min(count_over_time(http_requests_total{job="gateway"}[{{window}}]))'
  p95_ttft_ms:
    bucket_rates: 'rate(vllm:time_to_first_token_seconds_bucket{job="vllm",model_name="my-model"}[{{window}}])'
    sample_count: 'sum(increase(vllm:time_to_first_token_seconds_count{job="vllm",model_name="my-model"}[{{window}}]))'
    source_timestamp: 'min(timestamp(vllm:time_to_first_token_seconds_count{job="vllm",model_name="my-model"}))'
    source_samples: 'min(count_over_time(vllm:time_to_first_token_seconds_count{job="vllm",model_name="my-model"}[{{window}}]))'
  p95_itl_ms:
    bucket_rates: 'rate(vllm:inter_token_latency_seconds_bucket{job="vllm",model_name="my-model"}[{{window}}])'
    sample_count: 'sum(increase(vllm:inter_token_latency_seconds_count{job="vllm",model_name="my-model"}[{{window}}]))'
    source_timestamp: 'min(timestamp(vllm:inter_token_latency_seconds_count{job="vllm",model_name="my-model"}))'
    source_samples: 'min(count_over_time(vllm:inter_token_latency_seconds_count{job="vllm",model_name="my-model"}[{{window}}]))'
```

The latency expressions must preserve per-instance `le` bucket series.
The collector wraps each in `histogram_quantile(0.95, sum by (le) (...))`,
aggregating buckets before calculating the quantile, and converts seconds to
milliseconds. It checks counts of histogram observations, which for ITL are
inter-token observations rather than request counts. `increase` and `rate`
handle Prometheus counter resets. Choose a window and minimum sample threshold
appropriate for the workload. Insufficient samples prevent collection.

```bash
autopilot collect-prometheus --config prometheus.yaml --output telemetry.jsonl
autopilot reconcile --plan deployment_plan.yaml --telemetry telemetry.jsonl \
  --window-seconds 300 --output reconcile/
```

By default, the collector ends at the most recent completed boundary. Set
`--end-time` to an earlier Unix timestamp on a boundary for replay. The
command publishes `telemetry.jsonl.quality.json` with source ages, scrape and
latency sample counts, and the SHA-256 of the JSONL. If collection fails, it
does not publish new telemetry; an older output file may remain, so check the
command exit status and the quality hash before using the output.

Freshness uses the values returned by the configured `source_timestamp`
expressions, not the timestamp of a calculated PromQL result. The operator must
write these expressions against all actual raw inputs. For composite queries
such as an error ratio, include the sources of both numerator and denominator.
A source disappearing entirely from Prometheus cannot be detected by
`min(timestamp(...))` alone; compare expected and discovered targets in the
monitoring system. Reconcile's JSONL format does not encode unknown values, so
no output is produced when required measurements are absent.

## Optional Prometheus engine integration test

To test actual PromQL evaluation against a local Prometheus executable, set
`AUTOPILOT_PROMETHEUS_BINARY` to its path and run:

```bash
AUTOPILOT_PROMETHEUS_BINARY=/path/to/prometheus \
  python -m pytest tests/test_prometheus_real_integration.py -q -rs
```

The test is skipped unless the binary is explicitly provided. It starts an
isolated Prometheus and a synthetic metrics exporter on loopback using temporary
storage, then checks histogram aggregation, source-window quality, missing
series rejection and process cleanup. All input is synthetic; this does not
validate any real vLLM, GPU exporter, Kubernetes cluster, or production metric
configuration. The test has bounded startup and cleanup waits.
