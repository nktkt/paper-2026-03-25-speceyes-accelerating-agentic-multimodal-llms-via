"""Abstract and simulated model interfaces (Section 3.2).

Provides:
- SmallModel: Non-agentic, tool-free MLLM (M_S, e.g., Qwen3-VL-2B)
- AgenticModel: Large agentic MLLM (M_L, e.g., DeepEyes/Thyme)
- Simulated implementations for testing
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod

import numpy as np

from speceyes.tools import PerceptionTool, SimulatedCrop, SimulatedOCR, SimulatedZoomIn
from speceyes.types import Answer, Query


class SmallModel(ABC):
    """Abstract small non-agentic MLLM (M_S).

    Generates answers from the original image alone, without any tool invocation.
    Returns both the answer text and per-token logit vectors.
    """

    @abstractmethod
    def predict(self, query: Query) -> Answer:
        """Generate a speculative answer with logits (Phase II).

        Args:
            query: The visual QA query.

        Returns:
            Answer with text and logit sequence.
        """

    @property
    @abstractmethod
    def name(self) -> str:
        """Model name."""


class AgenticModel(ABC):
    """Abstract large agentic MLLM (M_L).

    Performs multi-step perception-reasoning loops with tool invocation.
    """

    @abstractmethod
    def judge_tool_necessity(self, query: Query) -> bool:
        """Phase I: Heuristic tool-use judgment (Eq. 5).

        Returns True if tools are deemed necessary (g=1), False otherwise (g=0).
        """

    @abstractmethod
    def predict_with_tools(self, query: Query) -> Answer:
        """Phase IV: Full agentic fallback (Eq. 8).

        Execute the complete stateful perception-reasoning loop.
        """

    @property
    @abstractmethod
    def name(self) -> str:
        """Model name."""


class SimulatedSmallModel(SmallModel):
    """Simulated small model that generates synthetic logits.

    Produces logit vectors where the "confidence" is controlled by a parameter.
    High-confidence queries produce logits with a dominant top token;
    low-confidence queries produce more uniform logit distributions.
    """

    def __init__(
        self,
        vocab_size: int = 32000,
        answer_length: int = 5,
        inference_ms: float = 20.0,
        confidence: float = 0.8,
        seed: int | None = None,
    ) -> None:
        self._vocab_size = vocab_size
        self._answer_length = answer_length
        self._inference_ms = inference_ms
        self._confidence = confidence
        self._rng = np.random.default_rng(seed)

    @property
    def name(self) -> str:
        return "SimulatedSmallModel"

    def predict(self, query: Query) -> Answer:
        time.sleep(self._inference_ms / 1000.0)

        # Generate synthetic logit vectors
        # Higher confidence -> larger gap between top logit and rest
        logits = []
        for _ in range(self._answer_length):
            base = self._rng.standard_normal(self._vocab_size)
            # Scale the top logit based on confidence
            top_idx = self._rng.integers(0, self._vocab_size)
            boost = self._confidence * 10.0  # Maps [0,1] -> [0,10]
            base[top_idx] += boost
            logits.append(base)

        return Answer(
            text=f"simulated_answer_{query.query_id}",
            logits=logits,
            model_name=self.name,
        )


class SimulatedAgenticModel(AgenticModel):
    """Simulated agentic model with configurable tool-use behavior.

    Simulates:
    - Phase I judgment: configurable tool-necessity probability
    - Phase IV: multi-step tool invocation with configurable depth
    """

    def __init__(
        self,
        tools: list[PerceptionTool] | None = None,
        max_depth: int = 5,
        tool_necessity_prob: float = 0.2,
        llm_step_ms: float = 100.0,
        judgment_ms: float = 10.0,
        seed: int | None = None,
    ) -> None:
        self._tools = tools or [SimulatedZoomIn(), SimulatedCrop(), SimulatedOCR()]
        self._max_depth = max_depth
        self._tool_necessity_prob = tool_necessity_prob
        self._llm_step_ms = llm_step_ms
        self._judgment_ms = judgment_ms
        self._rng = np.random.default_rng(seed)

    @property
    def name(self) -> str:
        return "SimulatedAgenticModel"

    def judge_tool_necessity(self, query: Query) -> bool:
        """Simulate Phase I binary judgment."""
        time.sleep(self._judgment_ms / 1000.0)
        return bool(self._rng.random() < self._tool_necessity_prob)

    def predict_with_tools(self, query: Query) -> Answer:
        """Simulate multi-step agentic reasoning with tool invocation."""
        depth = self._rng.integers(1, self._max_depth + 1)
        total_latency = 0.0

        for step in range(depth):
            # LLM reasoning step
            time.sleep(self._llm_step_ms / 1000.0)
            total_latency += self._llm_step_ms

            # Tool invocation step
            tool = self._tools[step % len(self._tools)]
            result = tool.execute({})
            total_latency += result.latency_ms

        return Answer(
            text=f"agentic_answer_{query.query_id}",
            logits=[],  # Agentic model doesn't return logits for gating
            model_name=self.name,
        )
