"""Answer separability score computation (Section 3.3 of the paper).

Implements token-level separability S_sep^(n) and four aggregation strategies:
- log: geometric mean of max-softmax probabilities (Eq. 11)
- mean: arithmetic mean of token separabilities (Eq. 13)
- min: minimum token separability (Eq. 13, default)
- bottom: mean of bottom-r fraction of token separabilities (Eq. 13)
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from speceyes.types import LogitSequence, LogitVector

AggregationStrategy = Literal["log", "mean", "min", "bottom"]


def token_separability(logits: LogitVector, k: int = 64, epsilon: float = 1e-6) -> float:
    """Compute token-level separability score S_sep^(n) (Eq. 12).

    S_sep^(n) = (l_[1]^(n) - mu_K^(n)) / (sigma_K^(n) + epsilon)

    where l_[1] is the top logit, and mu_K, sigma_K are the mean and std
    of the top-K logits.

    Args:
        logits: Logit vector of shape (vocab_size,).
        k: Number of top logits to consider.
        epsilon: Small constant for numerical stability.

    Returns:
        Token-level separability score.
    """
    logits = np.asarray(logits, dtype=np.float64)
    effective_k = min(k, len(logits))
    top_k = np.partition(logits, -effective_k)[-effective_k:]
    top_k_sorted = np.sort(top_k)[::-1]

    top_1 = top_k_sorted[0]
    mu_k = float(np.mean(top_k_sorted))
    sigma_k = float(np.std(top_k_sorted))

    return float((top_1 - mu_k) / (sigma_k + epsilon))


def max_softmax_probability(logits: LogitVector) -> float:
    """Compute p_max^(n) = max_v softmax(l^(n))_v (Eq. 10).

    Uses the log-sum-exp trick for numerical stability.
    """
    logits = np.asarray(logits, dtype=np.float64)
    max_logit = np.max(logits)
    log_sum_exp = max_logit + np.log(np.sum(np.exp(logits - max_logit)))
    result: float = float(np.exp(max_logit - log_sum_exp))
    return result


def _sigmoid(x: float) -> float:
    """Sigmoid normalization."""
    if x >= 0:
        return float(1.0 / (1.0 + np.exp(-x)))
    exp_x = np.exp(x)
    return float(exp_x / (1.0 + exp_x))


def aggregate_separability(
    logit_sequence: LogitSequence,
    strategy: AggregationStrategy = "min",
    k: int = 64,
    epsilon: float = 1e-6,
    bottom_ratio: float = 0.2,
) -> float:
    """Compute answer-level separability score by aggregating token scores.

    Args:
        logit_sequence: List of logit vectors, one per generated token.
        strategy: Aggregation strategy ("log", "mean", "min", "bottom").
        k: Top-K for token-level separability.
        epsilon: Numerical stability constant.
        bottom_ratio: Fraction r for bottom aggregation (default 0.2).

    Returns:
        Aggregated answer-level confidence score in [0, 1] (sigmoid-normalized).
    """
    if not logit_sequence:
        return 0.0

    if strategy == "log":
        # S_log = exp(1/|y| * sum(log(p_max^(n)))) (Eq. 11)
        # This is the geometric mean of max-softmax probabilities
        log_probs = [np.log(max_softmax_probability(v) + epsilon) for v in logit_sequence]
        return float(np.exp(np.mean(log_probs)))

    # For sep-based strategies, compute per-token separability scores
    token_scores = [token_separability(v, k=k, epsilon=epsilon) for v in logit_sequence]

    if strategy == "mean":
        raw = float(np.mean(token_scores))
    elif strategy == "min":
        raw = float(np.min(token_scores))
    elif strategy == "bottom":
        n_bottom = max(1, int(np.ceil(bottom_ratio * len(token_scores))))
        sorted_scores = sorted(token_scores)
        raw = float(np.mean(sorted_scores[:n_bottom]))
    else:
        raise ValueError(f"Unknown aggregation strategy: {strategy}")

    return _sigmoid(raw)
