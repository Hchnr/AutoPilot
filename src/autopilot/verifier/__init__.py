"""Local launch verification: run a deployment plan against a real
llama.cpp server on this machine, measure TTFT/ITL under load, and judge
the plan against the SLO.

This closes the loop the planner cannot close on its own: AutoPilot never
runs inference itself — its latency numbers are interpolations of
user-supplied profiling data. `autopilot verify` starts an actual
inference server from the plan's parameters, drives traffic through it,
and reports what really happened.
"""
