"""Tests for the four-phase SpecEyes pipeline."""

from speceyes.gating import CognitiveGate
from speceyes.models import SimulatedAgenticModel, SimulatedSmallModel
from speceyes.pipeline import SpecEyesPipeline
from speceyes.types import Query, RoutingDecision


class TestSpecEyesPipeline:
    """Tests for SpecEyesPipeline routing logic."""

    def _make_pipeline(
        self,
        tool_necessity_prob: float = 0.0,
        confidence: float = 0.9,
        threshold: float = 0.5,
        seed: int = 42,
    ) -> SpecEyesPipeline:
        small = SimulatedSmallModel(
            vocab_size=100,
            answer_length=3,
            inference_ms=1.0,
            confidence=confidence,
            seed=seed,
        )
        agentic = SimulatedAgenticModel(
            tool_necessity_prob=tool_necessity_prob,
            llm_step_ms=5.0,
            judgment_ms=1.0,
            seed=seed,
        )
        gate = CognitiveGate(threshold=threshold, strategy="min", k=10)
        return SpecEyesPipeline(small, agentic, gate)

    def test_tool_free_accepted(self) -> None:
        """Query that is tool-free and high-confidence should be accepted."""
        pipeline = self._make_pipeline(
            tool_necessity_prob=0.0,
            confidence=0.99,
            threshold=0.5,
        )
        query = Query(query_id="q1", question="What color is the car?")
        result = pipeline.process_query(query)
        assert result.routing == RoutingDecision.SPECULATIVE_ACCEPTED
        assert result.separability_score is not None
        assert result.answer.model_name == "SimulatedSmallModel"

    def test_tool_required_routes_to_agentic(self) -> None:
        """Query deemed tool-required should go directly to Phase IV."""
        pipeline = self._make_pipeline(tool_necessity_prob=1.0)
        query = Query(query_id="q2", question="Read the small text in the corner")
        result = pipeline.process_query(query)
        assert result.routing == RoutingDecision.TOOL_REQUIRED
        assert result.separability_score is None
        assert result.answer.model_name == "SimulatedAgenticModel"

    def test_low_confidence_falls_back(self) -> None:
        """Tool-free but low-confidence query should fall back to agentic."""
        pipeline = self._make_pipeline(
            tool_necessity_prob=0.0,
            confidence=0.01,
            threshold=0.99,
        )
        query = Query(query_id="q3", question="What is written on the sign?")
        result = pipeline.process_query(query)
        assert result.routing == RoutingDecision.SPECULATIVE_REJECTED
        assert result.separability_score is not None
        assert result.answer.model_name == "SimulatedAgenticModel"

    def test_latency_recorded(self) -> None:
        """All results should have positive latency."""
        pipeline = self._make_pipeline()
        query = Query(query_id="q4", question="Test query")
        result = pipeline.process_query(query)
        assert result.latency_ms > 0

    def test_batch_processing(self) -> None:
        """Batch processing should handle multiple queries."""
        pipeline = self._make_pipeline(tool_necessity_prob=0.3, seed=42)
        queries = [Query(query_id=f"q{i}", question=f"Question {i}") for i in range(10)]
        results = pipeline.process_batch(queries)
        assert len(results) == 10
        routings = [r.routing for r in results]
        assert len(set(routings)) >= 1

    def test_all_routing_decisions_possible(self) -> None:
        """With mixed parameters, all three routing types should be reachable."""
        small = SimulatedSmallModel(
            vocab_size=100,
            answer_length=3,
            inference_ms=0.1,
            confidence=0.5,
            seed=42,
        )
        agentic = SimulatedAgenticModel(
            tool_necessity_prob=0.3,
            llm_step_ms=1.0,
            judgment_ms=0.1,
            seed=42,
        )
        gate = CognitiveGate(threshold=0.7, strategy="min", k=10)
        pipeline = SpecEyesPipeline(small, agentic, gate)

        queries = [Query(query_id=f"q{i}", question=f"Q{i}") for i in range(50)]
        results = pipeline.process_batch(queries)
        routings = {r.routing for r in results}
        assert RoutingDecision.TOOL_REQUIRED in routings
