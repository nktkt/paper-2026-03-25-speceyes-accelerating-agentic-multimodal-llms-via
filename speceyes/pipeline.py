"""Four-phase SpecEyes pipeline (Section 3.2).

Phase I:   Heuristic tool-use judgment by M_L
Phase II:  Speculative prediction by M_S (tool-free)
Phase III: Confidence switching via cognitive gating
Phase IV:  Agentic fallback to M_L with full tool chain
"""

from __future__ import annotations

import time

from speceyes.gating import CognitiveGate
from speceyes.models import AgenticModel, SmallModel
from speceyes.types import PipelineResult, Query, RoutingDecision


class SpecEyesPipeline:
    """SpecEyes four-phase speculative acceleration pipeline.

    Routes queries through the four phases to minimize latency
    while preserving accuracy via cognitive gating.
    """

    def __init__(
        self,
        small_model: SmallModel,
        agentic_model: AgenticModel,
        gate: CognitiveGate,
    ) -> None:
        """Initialize the pipeline.

        Args:
            small_model: Non-agentic M_S for speculative prediction.
            agentic_model: Agentic M_L for judgment and fallback.
            gate: Cognitive gate for confidence switching.
        """
        self.small_model = small_model
        self.agentic_model = agentic_model
        self.gate = gate

    def process_query(self, query: Query) -> PipelineResult:
        """Process a single query through the four-phase pipeline.

        Args:
            query: The visual QA query to process.

        Returns:
            PipelineResult with the answer, routing decision, and metrics.
        """
        start_time = time.perf_counter()

        # Phase I: Heuristic tool-use judgment
        tool_needed = self.agentic_model.judge_tool_necessity(query)

        if tool_needed:
            # Route directly to Phase IV: agentic fallback
            answer = self.agentic_model.predict_with_tools(query)
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            return PipelineResult(
                query=query,
                answer=answer,
                routing=RoutingDecision.TOOL_REQUIRED,
                separability_score=None,
                latency_ms=elapsed_ms,
            )

        # Phase II: Speculative prediction by small model
        speculative_answer = self.small_model.predict(query)

        # Phase III: Confidence switching via cognitive gating
        gating_result = self.gate.evaluate(speculative_answer.logits)

        if gating_result.accepted:
            # Accept speculative answer - bypass agentic pipeline entirely
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            return PipelineResult(
                query=query,
                answer=speculative_answer,
                routing=RoutingDecision.SPECULATIVE_ACCEPTED,
                separability_score=gating_result.score,
                latency_ms=elapsed_ms,
            )

        # Phase IV: Agentic fallback (gating rejected)
        answer = self.agentic_model.predict_with_tools(query)
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        return PipelineResult(
            query=query,
            answer=answer,
            routing=RoutingDecision.SPECULATIVE_REJECTED,
            separability_score=gating_result.score,
            latency_ms=elapsed_ms,
        )

    def process_batch(self, queries: list[Query]) -> list[PipelineResult]:
        """Process a batch of queries sequentially.

        Note: In a real system, Phase I and Phase II would be batch-parallelized.
        This sequential implementation preserves correctness for testing.

        Args:
            queries: List of queries to process.

        Returns:
            List of PipelineResults.
        """
        return [self.process_query(q) for q in queries]
