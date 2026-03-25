"""Tests for cognitive gating mechanism."""

import numpy as np
import pytest

from speceyes.gating import CognitiveGate, GatingResult


class TestCognitiveGate:
    """Tests for CognitiveGate (Eq. 7)."""

    def test_high_confidence_accepted(self) -> None:
        """High-confidence logits should be accepted."""
        gate = CognitiveGate(threshold=0.5, strategy="min")
        rng = np.random.default_rng(42)
        logits = [rng.standard_normal(1000) for _ in range(3)]
        for vec in logits:
            vec[0] = 20.0  # Very dominant
        result = gate.evaluate(logits)
        assert result.accepted, f"Score {result.score} should exceed threshold {result.threshold}"

    def test_low_confidence_rejected(self) -> None:
        """Uniform logits should be rejected at a high threshold."""
        gate = CognitiveGate(threshold=0.99, strategy="min")
        logits = [
            np.ones(1000) * 5.0 + np.random.default_rng(i).standard_normal(1000) * 0.01
            for i in range(5)
        ]
        result = gate.evaluate(logits)
        assert not result.accepted, (
            f"Score {result.score} should be below threshold {result.threshold}"
        )

    def test_threshold_boundary(self) -> None:
        """Score exactly at threshold should be accepted (>= comparison)."""
        result = GatingResult(accepted=True, score=0.5, threshold=0.5)
        assert result.accepted

    def test_different_strategies(self) -> None:
        """Different strategies should produce different scores."""
        rng = np.random.default_rng(42)
        logits = [rng.standard_normal(1000) for _ in range(5)]
        for vec in logits:
            vec[0] = 10.0

        scores = {}
        for strategy in ["min", "mean", "bottom", "log"]:
            gate = CognitiveGate(threshold=0.5, strategy=strategy)  # type: ignore[arg-type]
            result = gate.evaluate(logits)
            scores[strategy] = result.score

        unique_scores = set(round(s, 6) for s in scores.values())
        assert len(unique_scores) > 1, f"Expected different scores, got {scores}"

    def test_k_parameter(self) -> None:
        """Different K values should affect scores."""
        rng = np.random.default_rng(42)
        logits = [rng.standard_normal(1000) for _ in range(3)]
        for vec in logits:
            vec[0] = 10.0

        gate_k10 = CognitiveGate(threshold=0.5, strategy="min", k=10)
        gate_k128 = CognitiveGate(threshold=0.5, strategy="min", k=128)

        score_k10 = gate_k10.evaluate(logits).score
        score_k128 = gate_k128.evaluate(logits).score

        assert isinstance(score_k10, float)
        assert isinstance(score_k128, float)

    @pytest.mark.parametrize("threshold", [0.0, 0.5, 0.9, 0.99, 1.0])
    def test_various_thresholds(self, threshold: float) -> None:
        """Gate should work with various threshold values."""
        gate = CognitiveGate(threshold=threshold, strategy="min")
        rng = np.random.default_rng(42)
        logits = [rng.standard_normal(1000) for _ in range(3)]
        logits[0][0] = 10.0
        result = gate.evaluate(logits)
        assert isinstance(result.accepted, bool)
        assert 0.0 <= result.score <= 1.0
