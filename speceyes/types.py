"""Data types for the SpecEyes framework."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np
import numpy.typing as npt

LogitVector = npt.NDArray[np.floating[Any]]  # shape: (vocab_size,)
LogitSequence = list[Any]  # list of LogitVector (numpy arrays)


class RoutingDecision(Enum):
    """Where a query ends up in the four-phase pipeline."""

    TOOL_REQUIRED = "tool_required"  # Phase I -> Phase IV directly
    SPECULATIVE_ACCEPTED = "speculative_accepted"  # Phase I -> II -> III (accepted)
    SPECULATIVE_REJECTED = "speculative_rejected"  # Phase I -> II -> III -> IV (rejected)


@dataclass
class Query:
    """A visual question-answering query."""

    query_id: str
    question: str
    image_path: str | None = None  # None for simulated queries
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Answer:
    """An answer produced by either the small or large model."""

    text: str
    logits: LogitSequence = field(default_factory=list)
    model_name: str = ""


@dataclass
class PipelineResult:
    """Result of processing a query through the SpecEyes pipeline."""

    query: Query
    answer: Answer
    routing: RoutingDecision
    separability_score: float | None = None  # None if routed directly to agentic
    latency_ms: float = 0.0


@dataclass
class ServingMetrics:
    """Metrics from a batch serving run."""

    batch_size: int
    total_queries: int
    tool_free_count: int  # Passed Phase I screening (beta * B)
    accepted_count: int  # Passed Phase III gating (alpha * beta * B)
    fallback_count: int  # Went to agentic fallback ((1 - alpha*beta) * B)
    beta: float  # Tool-free screening ratio
    alpha: float  # Cognitive gate acceptance rate
    total_latency_ms: float
    baseline_latency_ms: float  # What pure agentic would cost
    speedup: float  # baseline / actual
    theoretical_speedup: float  # 1 / (1 - beta * alpha)
