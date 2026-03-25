"""Tests for heterogeneous parallel funnel serving."""

import pytest

from speceyes.serving import (
    LatencyConfig,
    compute_baseline_latency,
    compute_expected_latency,
    compute_theoretical_speedup,
    simulate_throughput_sweep,
)


class TestTheoreticalSpeedup:
    """Tests for compute_theoretical_speedup (Eq. 16)."""

    def test_no_bypass(self) -> None:
        """No bypass (beta*alpha=0) should yield 1x speedup."""
        assert compute_theoretical_speedup(0.0, 0.0) == pytest.approx(1.0)
        assert compute_theoretical_speedup(0.5, 0.0) == pytest.approx(1.0)
        assert compute_theoretical_speedup(0.0, 0.5) == pytest.approx(1.0)

    def test_half_bypass(self) -> None:
        """beta*alpha=0.5 should yield 2x speedup."""
        assert compute_theoretical_speedup(1.0, 0.5) == pytest.approx(2.0)
        assert compute_theoretical_speedup(0.5, 1.0) == pytest.approx(2.0)

    def test_high_bypass(self) -> None:
        """beta*alpha=0.8 should yield 5x speedup."""
        assert compute_theoretical_speedup(1.0, 0.8) == pytest.approx(5.0)

    def test_full_bypass_is_inf(self) -> None:
        """beta*alpha=1.0 should yield infinite speedup."""
        result = compute_theoretical_speedup(1.0, 1.0)
        assert result == float("inf")

    def test_paper_reported_values(self) -> None:
        """Check speedup at beta=0.8, alpha=0.71 (paper's average values)."""
        # beta*alpha = 0.568, speedup ~= 1/(1-0.568) ~= 2.31
        speedup = compute_theoretical_speedup(0.8, 0.71)
        assert speedup == pytest.approx(2.315, rel=0.01)


class TestExpectedLatency:
    """Tests for compute_expected_latency (Eq. 9)."""

    def test_no_bypass_equals_baseline_plus_overhead(self) -> None:
        """With no bypass, latency = c_J + L_agent."""
        config = LatencyConfig(
            judgment_ms=10.0,
            small_model_ms=20.0,
            agentic_step_ms=150.0,
            agentic_depth=3.0,
        )
        latency = compute_expected_latency(0.0, 0.0, config)
        # E[L] = c_J + 0*c_S + 1.0*L_agent = 10 + 450 = 460
        assert latency == pytest.approx(460.0)

    def test_full_bypass_minimal_latency(self) -> None:
        """Full bypass should yield c_J + c_S."""
        config = LatencyConfig(
            judgment_ms=10.0,
            small_model_ms=20.0,
            agentic_step_ms=150.0,
            agentic_depth=3.0,
        )
        latency = compute_expected_latency(1.0, 1.0, config)
        # E[L] = c_J + 1.0*c_S + 0*L_agent = 10 + 20 = 30
        assert latency == pytest.approx(30.0)

    def test_partial_bypass(self) -> None:
        """Partial bypass should reduce latency proportionally."""
        config = LatencyConfig(
            judgment_ms=10.0,
            small_model_ms=20.0,
            agentic_step_ms=150.0,
            agentic_depth=3.0,
        )
        # beta=0.8, alpha=0.5 => beta*alpha=0.4
        latency = compute_expected_latency(0.8, 0.5, config)
        # E[L] = 10 + 0.8*20 + 0.6*450 = 10 + 16 + 270 = 296
        assert latency == pytest.approx(296.0)


class TestBaselineLatency:
    """Tests for compute_baseline_latency (Eq. 3)."""

    def test_baseline(self) -> None:
        config = LatencyConfig(agentic_step_ms=150.0, agentic_depth=3.0)
        assert compute_baseline_latency(config) == pytest.approx(450.0)


class TestThroughputSweep:
    """Tests for simulate_throughput_sweep."""

    def test_sweep_output_shape(self) -> None:
        """Should return correct number of results."""
        results = simulate_throughput_sweep(
            beta_values=[0.5, 0.8],
            alpha_values=[0.3, 0.7, 1.0],
        )
        assert len(results) == 6  # 2 * 3

    def test_sweep_speedup_monotonic_in_alpha(self) -> None:
        """Speedup should increase with alpha for fixed beta."""
        results = simulate_throughput_sweep(
            beta_values=[0.8],
            alpha_values=[0.0, 0.3, 0.5, 0.7, 1.0],
        )
        speedups = [r["speedup"] for r in results]
        for i in range(len(speedups) - 1):
            assert speedups[i] <= speedups[i + 1], (
                f"Speedup should be monotonically increasing: {speedups}"
            )

    def test_sweep_keys(self) -> None:
        """Each result should contain expected keys."""
        results = simulate_throughput_sweep(
            beta_values=[0.5],
            alpha_values=[0.5],
        )
        expected_keys = {
            "beta",
            "alpha",
            "expected_latency_ms",
            "baseline_latency_ms",
            "speedup",
            "theoretical_speedup",
        }
        assert set(results[0].keys()) == expected_keys
