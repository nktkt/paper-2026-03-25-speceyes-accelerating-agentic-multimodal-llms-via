"""End-to-end demonstration of the SpecEyes framework.

This script demonstrates:
1. The four-phase pipeline with simulated models
2. Answer separability score computation
3. Cognitive gating decisions
4. Throughput speedup analysis
"""

from __future__ import annotations

import numpy as np

from speceyes import (
    CognitiveGate,
    HeterogeneousParallelFunnel,
    LatencyConfig,
    Query,
    RoutingDecision,
    SimulatedAgenticModel,
    SimulatedSmallModel,
    SpecEyesPipeline,
    aggregate_separability,
    compute_expected_latency,
    compute_theoretical_speedup,
    token_separability,
)


def demo_separability_scores() -> None:
    """Demonstrate answer separability computation."""
    print("=" * 70)
    print("1. ANSWER SEPARABILITY SCORE DEMONSTRATION")
    print("=" * 70)

    rng = np.random.default_rng(42)

    # High-confidence logits: one dominant token
    print("\n--- High-confidence logits (dominant top token) ---")
    high_conf_logits = []
    for _ in range(5):
        vec = rng.standard_normal(32000)
        vec[rng.integers(0, 32000)] += 15.0
        high_conf_logits.append(vec)

    for strategy in ["min", "mean", "bottom", "log"]:
        score = aggregate_separability(high_conf_logits, strategy=strategy)  # type: ignore[arg-type]
        print(f"  S_sep ({strategy:6s}): {score:.4f}")

    # Low-confidence logits: nearly uniform
    print("\n--- Low-confidence logits (near-uniform) ---")
    low_conf_logits = []
    for _ in range(5):
        vec = np.ones(32000) * 5.0 + rng.standard_normal(32000) * 0.1
        low_conf_logits.append(vec)

    for strategy in ["min", "mean", "bottom", "log"]:
        score = aggregate_separability(low_conf_logits, strategy=strategy)  # type: ignore[arg-type]
        print(f"  S_sep ({strategy:6s}): {score:.4f}")

    # Token-level separability
    print("\n--- Token-level separability examples ---")
    dominant = np.zeros(32000)
    dominant[0] = 20.0
    print(f"  Dominant logit:        S_sep = {token_separability(dominant):.2f}")

    competitive = np.zeros(32000)
    competitive[0] = 10.0
    competitive[1] = 9.8
    print(f"  Two close competitors: S_sep = {token_separability(competitive):.2f}")

    uniform = np.ones(32000)
    print(f"  Uniform logits:        S_sep = {token_separability(uniform):.2f}")


def demo_pipeline() -> None:
    """Demonstrate the four-phase pipeline."""
    print("\n" + "=" * 70)
    print("2. FOUR-PHASE PIPELINE DEMONSTRATION")
    print("=" * 70)

    small = SimulatedSmallModel(
        vocab_size=1000,
        answer_length=5,
        inference_ms=1.0,
        confidence=0.8,
        seed=42,
    )
    agentic = SimulatedAgenticModel(
        tool_necessity_prob=0.3,
        llm_step_ms=5.0,
        judgment_ms=1.0,
        seed=42,
    )
    gate = CognitiveGate(threshold=0.7, strategy="min", k=64)

    pipeline = SpecEyesPipeline(small, agentic, gate)

    queries = [
        Query("q1", "What color is the car?"),
        Query("q2", "Read the serial number on the label"),
        Query("q3", "How many people are in the image?"),
        Query("q4", "What brand logo is on the building?"),
        Query("q5", "Is the traffic light red or green?"),
        Query("q6", "What text is written on the small sign?"),
        Query("q7", "What is the main object in the image?"),
        Query("q8", "Describe the weather in the image"),
        Query("q9", "What is the license plate number?"),
        Query("q10", "Is there a dog in the image?"),
    ]

    print(f"\nProcessing {len(queries)} queries...\n")
    results = pipeline.process_batch(queries)

    counts: dict[RoutingDecision, int] = {r: 0 for r in RoutingDecision}
    for result in results:
        counts[result.routing] += 1
        if result.separability_score is not None:
            sep_str = f"{result.separability_score:.4f}"
        else:
            sep_str = "N/A"
        print(
            f"  {result.query.query_id}: {result.routing.value:25s} | "
            f"S_sep={sep_str:>8s} | "
            f"latency={result.latency_ms:.1f}ms | "
            f"model={result.answer.model_name}"
        )

    print("\n  Summary:")
    n_tool = counts[RoutingDecision.TOOL_REQUIRED]
    n_accept = counts[RoutingDecision.SPECULATIVE_ACCEPTED]
    n_reject = counts[RoutingDecision.SPECULATIVE_REJECTED]
    print(f"    Tool-required (Phase I -> IV):     {n_tool}")
    print(f"    Speculative accepted (Phase III):   {n_accept}")
    print(f"    Speculative rejected (Phase IV):    {n_reject}")


def demo_throughput_analysis() -> None:
    """Demonstrate throughput speedup analysis."""
    print("\n" + "=" * 70)
    print("3. THROUGHPUT SPEEDUP ANALYSIS")
    print("=" * 70)

    # Paper-reported parameters
    print("\n--- Theoretical speedup (Eq. 16): 1 / (1 - beta * alpha) ---")
    test_cases = [
        (0.8, 0.71, "Paper average (beta=0.8, alpha=0.71)"),
        (0.9, 0.8, "High bypass (beta=0.9, alpha=0.8)"),
        (0.5, 0.5, "Moderate bypass (beta=0.5, alpha=0.5)"),
        (0.3, 0.3, "Low bypass (beta=0.3, alpha=0.3)"),
    ]
    for beta, alpha, label in test_cases:
        speedup = compute_theoretical_speedup(beta, alpha)
        print(f"  {label}: {speedup:.2f}x")

    # Expected latency analysis
    print("\n--- Expected latency (Eq. 9) ---")
    config = LatencyConfig(
        judgment_ms=10.0,
        small_model_ms=20.0,
        agentic_step_ms=150.0,
        agentic_depth=3.0,
    )
    baseline = config.agentic_depth * config.agentic_step_ms
    print(f"  Baseline agentic latency: {baseline:.0f}ms")
    for beta, alpha, label in test_cases:
        latency = compute_expected_latency(beta, alpha, config)
        actual_speedup = baseline / latency
        print(f"  {label}: {latency:.0f}ms ({actual_speedup:.2f}x)")

    # Sweep analysis
    print("\n--- Beta-Alpha sweep (speedup map) ---")
    betas = [0.2, 0.4, 0.6, 0.8, 1.0]
    alphas = [0.2, 0.4, 0.6, 0.8, 1.0]

    header = "beta\\alpha"
    print(f"  {header:>10s}", end="")
    for a in alphas:
        print(f"  {a:>5.1f}", end="")
    print()

    for b in betas:
        print(f"  {b:>10.1f}", end="")
        for a in alphas:
            s = compute_theoretical_speedup(b, a)
            if s == float("inf"):
                print(f"  {'inf':>5s}", end="")
            else:
                print(f"  {s:>5.2f}", end="")
        print()


def demo_serving_simulation() -> None:
    """Demonstrate heterogeneous parallel funnel serving."""
    print("\n" + "=" * 70)
    print("4. HETEROGENEOUS PARALLEL FUNNEL SERVING SIMULATION")
    print("=" * 70)

    small = SimulatedSmallModel(
        vocab_size=1000,
        answer_length=5,
        inference_ms=1.0,
        confidence=0.85,
        seed=42,
    )
    agentic = SimulatedAgenticModel(
        tool_necessity_prob=0.2,
        llm_step_ms=5.0,
        judgment_ms=1.0,
        seed=42,
    )
    gate = CognitiveGate(threshold=0.7, strategy="min", k=64)

    funnel = HeterogeneousParallelFunnel(small, agentic, gate)

    queries = [Query(f"q{i}", f"Question {i}") for i in range(30)]

    _results, metrics = funnel.serve_batch(queries)

    print(f"\n  Batch size:              {metrics.batch_size}")
    print(f"  Tool-free (Phase I):     {metrics.tool_free_count} ({metrics.beta:.1%})")
    print(f"  Accepted (Phase III):    {metrics.accepted_count} ({metrics.alpha:.1%} of tool-free)")
    print(f"  Fallback (Phase IV):     {metrics.fallback_count}")
    print(f"  beta:                    {metrics.beta:.3f}")
    print(f"  alpha:                   {metrics.alpha:.3f}")
    print(f"  beta * alpha:            {metrics.beta * metrics.alpha:.3f}")
    print(f"  Actual speedup:          {metrics.speedup:.2f}x")
    print(f"  Theoretical speedup:     {metrics.theoretical_speedup:.2f}x")
    print(f"  Total latency:           {metrics.total_latency_ms:.1f}ms")
    print(f"  Baseline latency (est):  {metrics.baseline_latency_ms:.1f}ms")


def main() -> None:
    """Run all demonstrations."""
    print("SpecEyes: Accelerating Agentic Multimodal LLMs")
    print("via Speculative Perception and Planning")
    print("(Unofficial Implementation - Demo with Simulated Models)")

    demo_separability_scores()
    demo_pipeline()
    demo_throughput_analysis()
    demo_serving_simulation()

    print("\n" + "=" * 70)
    print("DEMO COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
