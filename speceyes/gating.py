"""Cognitive gating mechanism (Section 3.3 of the paper).

Implements Phase III: Small MLLM Confidence Switching.
Decision rule (Eq. 7):
  - accept y_S if S_sep(y_S) >= tau
  - fallback to M_L if S_sep(y_S) < tau
"""

from __future__ import annotations

from dataclasses import dataclass

from speceyes.separability import AggregationStrategy, aggregate_separability
from speceyes.types import LogitSequence


@dataclass
class GatingResult:
    """Result of cognitive gating decision."""

    accepted: bool
    score: float
    threshold: float


class CognitiveGate:
    """Cognitive gating mechanism based on answer separability.

    Uses answer separability score S_sep to decide whether to accept
    the small model's speculative answer or fall back to the agentic model.
    """

    def __init__(
        self,
        threshold: float = 0.97,
        strategy: AggregationStrategy = "min",
        k: int = 64,
        epsilon: float = 1e-6,
        bottom_ratio: float = 0.2,
    ) -> None:
        """Initialize cognitive gate.

        Args:
            threshold: Acceptance threshold tau. Answers with S_sep >= tau are accepted.
            strategy: Aggregation strategy for token-level scores.
            k: Top-K for separability computation.
            epsilon: Numerical stability constant.
            bottom_ratio: Bottom fraction for "bottom" strategy.
        """
        self.threshold = threshold
        self.strategy = strategy
        self.k = k
        self.epsilon = epsilon
        self.bottom_ratio = bottom_ratio

    def evaluate(self, logit_sequence: LogitSequence) -> GatingResult:
        """Evaluate whether to accept a speculative answer.

        Args:
            logit_sequence: Logit vectors from the small model's generation.

        Returns:
            GatingResult with accept/reject decision and score.
        """
        score = aggregate_separability(
            logit_sequence,
            strategy=self.strategy,
            k=self.k,
            epsilon=self.epsilon,
            bottom_ratio=self.bottom_ratio,
        )
        return GatingResult(
            accepted=bool(score >= self.threshold),
            score=float(score),
            threshold=self.threshold,
        )
