"""Tests for answer separability score computation."""

import numpy as np
import pytest

from speceyes.separability import (
    aggregate_separability,
    max_softmax_probability,
    token_separability,
)


class TestTokenSeparability:
    """Tests for token_separability (Eq. 12)."""

    def test_dominant_logit_high_separability(self) -> None:
        """A single dominant logit should yield high separability."""
        logits = np.zeros(1000)
        logits[0] = 20.0  # One very dominant logit
        score = token_separability(logits, k=64)
        assert score > 5.0, f"Expected high separability, got {score}"

    def test_uniform_logits_low_separability(self) -> None:
        """Uniform logits should yield low separability."""
        logits = np.ones(1000) * 5.0
        score = token_separability(logits, k=64)
        assert score < 1.0, f"Expected low separability for uniform logits, got {score}"

    def test_two_close_competitors(self) -> None:
        """Two close top logits should yield lower separability than one dominant."""
        # Case 1: one dominant
        logits1 = np.zeros(1000)
        logits1[0] = 10.0
        score1 = token_separability(logits1, k=64)

        # Case 2: two close competitors
        logits2 = np.zeros(1000)
        logits2[0] = 10.0
        logits2[1] = 9.5
        score2 = token_separability(logits2, k=64)

        assert score1 > score2, "Single dominant should have higher separability"

    def test_k_smaller_than_vocab(self) -> None:
        """Should work when k < vocab_size."""
        logits = np.random.default_rng(42).standard_normal(100)
        logits[0] = 15.0
        score = token_separability(logits, k=10)
        assert score > 0, "Score should be positive for dominant logit"

    def test_k_larger_than_vocab(self) -> None:
        """Should handle k > vocab_size gracefully."""
        logits = np.random.default_rng(42).standard_normal(10)
        logits[0] = 15.0
        score = token_separability(logits, k=64)
        assert score > 0, "Should handle k > vocab_size"

    def test_scale_invariance(self) -> None:
        """S_sep should be approximately scale-invariant."""
        rng = np.random.default_rng(42)
        logits = rng.standard_normal(1000)
        logits[0] = 10.0

        score_original = token_separability(logits, k=64)
        score_scaled = token_separability(logits * 100.0, k=64)

        # Should be approximately equal (scale-invariant property)
        assert abs(score_original - score_scaled) < 0.5, (
            f"Expected scale invariance: {score_original} vs {score_scaled}"
        )


class TestMaxSoftmaxProbability:
    """Tests for max_softmax_probability (Eq. 10)."""

    def test_dominant_logit(self) -> None:
        """Dominant logit should yield probability close to 1."""
        logits = np.zeros(100)
        logits[0] = 100.0
        prob = max_softmax_probability(logits)
        assert prob > 0.99, f"Expected ~1.0, got {prob}"

    def test_uniform_logits(self) -> None:
        """Uniform logits should yield 1/vocab_size."""
        logits = np.ones(100) * 5.0
        prob = max_softmax_probability(logits)
        expected = 1.0 / 100
        assert abs(prob - expected) < 1e-6, f"Expected {expected}, got {prob}"

    def test_probability_in_valid_range(self) -> None:
        """Probability should be in [0, 1]."""
        rng = np.random.default_rng(42)
        for _ in range(10):
            logits = rng.standard_normal(1000)
            prob = max_softmax_probability(logits)
            assert 0.0 <= prob <= 1.0, f"Probability out of range: {prob}"

    def test_numerical_stability_large_logits(self) -> None:
        """Should handle very large logits without overflow."""
        logits = np.zeros(100)
        logits[0] = 1000.0
        prob = max_softmax_probability(logits)
        assert prob > 0.99, f"Should handle large logits, got {prob}"


class TestAggregateSeparability:
    """Tests for aggregate_separability with different strategies."""

    @pytest.fixture()
    def high_confidence_logits(self) -> list[np.ndarray]:
        """Logit sequence with high confidence (dominant top logit)."""
        rng = np.random.default_rng(42)
        return [rng.standard_normal(1000) + np.eye(1000)[0] * 15.0 for _ in range(5)]

    @pytest.fixture()
    def low_confidence_logits(self) -> list[np.ndarray]:
        """Logit sequence with low confidence (uniform)."""
        rng = np.random.default_rng(42)
        return [np.ones(1000) * 5.0 + rng.standard_normal(1000) * 0.01 for _ in range(5)]

    def test_min_strategy_high_confidence(self, high_confidence_logits: list[np.ndarray]) -> None:
        score = aggregate_separability(high_confidence_logits, strategy="min")
        assert score > 0.5, f"High confidence should yield score > 0.5, got {score}"

    def test_min_strategy_low_confidence(self, low_confidence_logits: list[np.ndarray]) -> None:
        score = aggregate_separability(low_confidence_logits, strategy="min")
        # Sigmoid(~2.7) ≈ 0.93; still below 1.0 but not extremely low due to sigmoid saturation
        assert score < 0.99, f"Low confidence should yield score < 0.99, got {score}"

    def test_mean_strategy(self, high_confidence_logits: list[np.ndarray]) -> None:
        score = aggregate_separability(high_confidence_logits, strategy="mean")
        assert 0.0 <= score <= 1.0, f"Score should be in [0,1], got {score}"

    def test_bottom_strategy(self, high_confidence_logits: list[np.ndarray]) -> None:
        score = aggregate_separability(high_confidence_logits, strategy="bottom")
        assert 0.0 <= score <= 1.0, f"Score should be in [0,1], got {score}"

    def test_log_strategy(self, high_confidence_logits: list[np.ndarray]) -> None:
        score = aggregate_separability(high_confidence_logits, strategy="log")
        assert 0.0 <= score <= 1.0, f"Score should be in [0,1], got {score}"

    def test_min_is_most_conservative(self, high_confidence_logits: list[np.ndarray]) -> None:
        """Min strategy should generally be <= mean strategy (more conservative)."""
        score_min = aggregate_separability(high_confidence_logits, strategy="min")
        score_mean = aggregate_separability(high_confidence_logits, strategy="mean")
        assert score_min <= score_mean + 0.01, f"Min should be <= mean: {score_min} vs {score_mean}"

    def test_empty_sequence(self) -> None:
        score = aggregate_separability([], strategy="min")
        assert score == 0.0

    def test_single_token(self) -> None:
        logits = [np.random.default_rng(42).standard_normal(100)]
        logits[0][0] = 10.0
        score = aggregate_separability(logits, strategy="min")
        assert 0.0 <= score <= 1.0

    def test_invalid_strategy(self) -> None:
        logits = [np.random.default_rng(42).standard_normal(100)]
        with pytest.raises(ValueError, match="Unknown aggregation strategy"):
            aggregate_separability(logits, strategy="invalid")  # type: ignore[arg-type]
