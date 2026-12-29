# HTTP scale-to-zero with KEDA

`keda-http-render` generates a KEDA HTTP Add-on 0.16 `InterceptorRoute` and
a KEDA `ScaledObject` for one Kubernetes Deployment. It reads the AutoPilot
plan and validates the requested maximum against its GPU budget and pool
capacity. The plan must explicitly declare `minimum_replicas: 0` in its SLO
snapshot. The command writes YAML; it does not create or modify cluster
resources.

KEDA, the HTTP Add-on, a Deployment and its Service must already exist.
Traffic must enter through the HTTP Add-on interceptor with a matching Host
header. The interceptor counts in-flight requests independently of the model
server, holds requests while the service scales from zero, and uses the
specified readiness timeout and pending limit. The pending limit is per
interceptor replica. Overflow is configured to return an error, or a fallback
Service can be specified for readiness timeout. Check ingress, client and
fallback behavior for your environment.

For each rendering command, supply the same configuration values. For example,
save them in shell arguments and create the route first:

```bash
keda_args=(
  --plan deployment_plan.yaml --route my-model --namespace inference
  --deployment my-model --service my-model --service-port 8000
  --host model.example.com --target-concurrency 8 --max-replicas 4
  --max-pending-requests 25 --readiness-seconds 120 --request-seconds 300
  --response-header-seconds 30 --cooldown-seconds 300
  --scaler-address keda-add-ons-http-external-scaler.keda:9090
)
autopilot keda-http-render "${keda_args[@]}" --resource route --output route.yaml
autopilot keda-http-render "${keda_args[@]}" --resource scaledobject --output scaledobject.yaml
```

Inspect the output and deploy the route first. Wait for its Ready condition
before creating the ScaledObject. KEDA documents this ordering because creating
the ScaledObject before the route exists can cause an incorrect fallback metric
specification.

```bash
kubectl apply -f route.yaml
kubectl wait --for=condition=Ready interceptorroute/my-model -n inference --timeout=120s
kubectl apply -f scaledobject.yaml
kubectl wait --for=condition=Ready scaledobject/my-model -n inference --timeout=120s
```

Once applied, KEDA/HPA continuously own the Deployment's replica count.
Coordinate or disable other replica controllers, including AutoPilot's
Kubernetes executor, for this Deployment. A manual change can otherwise be
reverted or conflict with KEDA. The generated maximum reflects the plan-time
snapshot and does not reserve cluster capacity.

To test the actual cold start, start with zero ready replicas, send a request
through the interceptor using the configured hostname, then check the request,
KEDA events and Deployment readiness. Test pending-limit overflow, a backend
that never becomes ready, and the optional fallback with representative client
timeouts. The command cannot verify cluster installation, ingress routing,
backend startup time or GPU availability.

KEDA's [v0.16 guide](https://keda.sh/http-add-on/0.16/user-guide/autoscale-an-app/)
and [InterceptorRoute reference](https://keda.sh/http-add-on/0.16/reference/interceptorroute/)
describe the API fields and installation requirements.

## Observe in-flight requests

The interceptor can expose route-level metrics to Prometheus independently of
the model replicas. With KEDA HTTP Add-on 0.16 metrics scraped, run:

```bash
autopilot keda-http-observe --prometheus-url http://localhost:9090 \
  --route my-model --namespace inference --window-seconds 300 \
  --max-source-age-seconds 60 --min-source-samples 2
```

The command sums `interceptor_request_concurrency` across the matching
`route_name` and `route_namespace` series and reports in-flight requests.
It checks the oldest returned raw sample timestamp and the minimum number of
scrapes per returned series. Add `--bearer-token-env` to name an environment
variable holding a Prometheus bearer token, and `--at` for a historical Unix
timestamp.

In-flight requests include requests being served as well as requests held
during cold starts. This measurement is not a count of queued requests or a
request-rate measurement. A missing, stale, non-finite or under-sampled
series is an error rather than an idle result. The query cannot establish that
every expected interceptor replica was scraped; compare Prometheus targets
with the actual interceptor fleet separately. This read-only command does not
create a reconcile action, change the workload or verify ingress routing.

See the [v0.16 metrics reference](https://keda.sh/http-add-on/0.16/reference/metrics/)
for the metric name and labels.
