"""SpecEyes: Accelerating Agentic Multimodal LLMs via Speculative Perception and Planning.

An unofficial implementation of the SpecEyes framework (arXiv: 2603.23483).
"""

from speceyes.gating import CognitiveGate, GatingResult
from speceyes.models import AgenticModel, SimulatedAgenticModel, SimulatedSmallModel, SmallModel
from speceyes.pipeline import SpecEyesPipeline
from speceyes.separability import (
    AggregationStrategy,
    aggregate_separability,
    max_softmax_probability,
    token_separability,
)
from speceyes.serving import (
    HeterogeneousParallelFunnel,
    LatencyConfig,
    compute_baseline_latency,
    compute_expected_latency,
    compute_theoretical_speedup,
    simulate_throughput_sweep,
)
from speceyes.types import Answer, PipelineResult, Query, RoutingDecision, ServingMetrics

__all__ = [
    "AgenticModel",
    "AggregationStrategy",
    "Answer",
    "CognitiveGate",
    "GatingResult",
    "HeterogeneousParallelFunnel",
    "LatencyConfig",
    "PipelineResult",
    "Query",
    "RoutingDecision",
    "ServingMetrics",
    "SimulatedAgenticModel",
    "SimulatedSmallModel",
    "SmallModel",
    "SpecEyesPipeline",
    "aggregate_separability",
    "compute_baseline_latency",
    "compute_expected_latency",
    "compute_theoretical_speedup",
    "max_softmax_probability",
    "simulate_throughput_sweep",
    "token_separability",
]
