# Timing material

The [benchmark script](../benchmark_216_topology.py) generates new timing
measurements for mapping and computing the three metrics. See the
[benchmark guide](../README_benchmark_216.md) for instructions. Outputs include
`metadata.json`, `per_architecture.csv`, `timing_summary.csv`, `summary.json`
and checkpoints.

Timing depends on hardware, software and system load. The original benchmark
logs are unavailable here. The older timing fields in
`training/graph_metrics_same_216.csv` cover a broader set of graph metrics.
[Recorded CNN training times](../../reproduction/data/architecture_training_time.csv)
measure a separate step.
