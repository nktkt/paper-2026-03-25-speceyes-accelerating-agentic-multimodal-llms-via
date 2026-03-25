"""Heterogeneous parallel funnel for throughput acceleration (Section 3.4).

Simulates the batch-parallel front-end and funnel-shaped serving
architecture described in the paper. Models the throughput speedup
formula: Theta_SpecEyes / Theta_agent ~= 1 / (1 - beta * alpha).
"""

from __future__ import annotations

from dataclasses import dataclass

from speceyes.gating import CognitiveGate
from speceyes.models import AgenticModel, SmallModel
from speceyes.pipeline import SpecEyesPipeline
from speceyes.types import PipelineResult, Query, RoutingDecision, ServingMetrics


@dataclass
class LatencyConfig:
    """Latency configuration for throughput modeling.

    All values in milliseconds.
    """

    judgment_ms: float = 10.0  # c_J: Phase I judgment cost
    small_model_ms: float = 20.0  # c_S: Phase II small model cost
    agentic_step_ms: float = 150.0  # c_llm + c_tool per step
    agentic_depth: float = 3.0  # Average agentic depth D


def compute_theoretical_speedup(beta: float, alpha: float) -> float:
    """Compute theoretical throughput speedup (Eq. 16).

    Speedup = 1 / (1 - beta * alpha)

    Args:
        beta: Tool-free screening ratio (Phase I).
        alpha: Cognitive gate acceptance rate (Phase III).

    Returns:
        Theoretical speedup factor.
    """
    product = beta * alpha
    if product >= 1.0:
        return float("inf")
    return 1.0 / (1.0 - product)


def compute_expected_latency(
    beta: float,
    alpha: float,
    config: LatencyConfig,
) -> float:
    """Compute expected per-query latency under SpecEyes (Eq. 9).

    E[L_SpecEyes] = c_J + beta * c_S + (1 - beta * alpha) * L_agent

    Args:
        beta: Tool-free screening ratio.
        alpha: Cognitive gate acceptance rate.
        config: Latency configuration.

    Returns:
        Expected per-query latency in milliseconds.
    """
    l_agent = config.agentic_depth * config.agentic_step_ms
    return config.judgment_ms + beta * config.small_model_ms + (1.0 - beta * alpha) * l_agent


def compute_baseline_latency(config: LatencyConfig) -> float:
    """Compute baseline agentic per-query latency (Eq. 3).

    L_agent = D * (c_llm + c_tool)
    """
    return config.agentic_depth * config.agentic_step_ms


class HeterogeneousParallelFunnel:
    """Heterogeneous parallel funnel serving architecture.

    Processes batches of queries through the SpecEyes pipeline
    and computes serving metrics including throughput speedup.
    """

    def __init__(
        self,
        small_model: SmallModel,
        agentic_model: AgenticModel,
        gate: CognitiveGate,
    ) -> None:
        self._pipeline = SpecEyesPipeline(small_model, agentic_model, gate)

    def serve_batch(self, queries: list[Query]) -> tuple[list[PipelineResult], ServingMetrics]:
        """Serve a batch of queries and compute metrics.

        In a real deployment, Phase I and II would run in parallel across
        the batch. Here we simulate the pipeline sequentially but compute
        the theoretical metrics accurately.

        Args:
            queries: Batch of queries to serve.

        Returns:
            Tuple of (results, metrics).
        """
        results = self._pipeline.process_batch(queries)

        # Compute empirical beta and alpha
        total = len(results)
        tool_free = sum(1 for r in results if r.routing != RoutingDecision.TOOL_REQUIRED)
        accepted = sum(1 for r in results if r.routing == RoutingDecision.SPECULATIVE_ACCEPTED)
        fallback = total - accepted

        beta = tool_free / total if total > 0 else 0.0
        alpha = accepted / tool_free if tool_free > 0 else 0.0

        total_latency = sum(r.latency_ms for r in results)
        # Estimate baseline: all queries go through agentic
        baseline_latency = sum(
            r.latency_ms for r in results if r.routing != RoutingDecision.SPECULATIVE_ACCEPTED
        )
        # Add estimated agentic cost for accepted queries
        avg_fallback_latency = baseline_latency / fallback if fallback > 0 else 0.0
        baseline_latency += accepted * avg_fallback_latency

        speedup = baseline_latency / total_latency if total_latency > 0 else 1.0
        theoretical = compute_theoretical_speedup(beta, alpha)

        return results, ServingMetrics(
            batch_size=total,
            total_queries=total,
            tool_free_count=tool_free,
            accepted_count=accepted,
            fallback_count=fallback,
            beta=beta,
            alpha=alpha,
            total_latency_ms=total_latency,
            baseline_latency_ms=baseline_latency,
            speedup=speedup,
            theoretical_speedup=theoretical,
        )


def simulate_throughput_sweep(
    beta_values: list[float],
    alpha_values: list[float],
    config: LatencyConfig | None = None,
) -> list[dict[str, float]]:
    """Simulate throughput for a sweep of beta and alpha values.

    Useful for generating accuracy-speedup trade-off curves.

    Args:
        beta_values: List of screening ratios to test.
        alpha_values: List of acceptance rates to test.
        config: Latency configuration (uses defaults if None).

    Returns:
        List of dicts with beta, alpha, expected_latency, baseline_latency, speedup.
    """
    if config is None:
        config = LatencyConfig()

    baseline = compute_baseline_latency(config)
    results = []

    for beta in beta_values:
        for alpha in alpha_values:
            expected = compute_expected_latency(beta, alpha, config)
            results.append(
                {
                    "beta": beta,
                    "alpha": alpha,
                    "expected_latency_ms": expected,
                    "baseline_latency_ms": baseline,
                    "speedup": baseline / expected if expected > 0 else float("inf"),
                    "theoretical_speedup": compute_theoretical_speedup(beta, alpha),
                }
            )

    return results
