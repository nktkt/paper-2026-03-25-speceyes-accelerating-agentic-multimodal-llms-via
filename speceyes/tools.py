"""Abstract and simulated perception tools (Section 3.1).

In the paper, tools include Zoom-in, Crop, OCR, etc.
We provide abstract interfaces and simulated implementations.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass
class ToolResult:
    """Result of a tool invocation."""

    tool_name: str
    observation: str
    latency_ms: float


class PerceptionTool(ABC):
    """Abstract base class for perception tools."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Tool name."""

    @abstractmethod
    def execute(self, state: dict[str, Any]) -> ToolResult:
        """Execute the tool on the current state.

        Args:
            state: Current query state containing image/region info.

        Returns:
            ToolResult with observation and latency.
        """


class SimulatedZoomIn(PerceptionTool):
    """Simulated zoom-in tool."""

    def __init__(self, latency_ms: float = 50.0) -> None:
        self._latency_ms = latency_ms

    @property
    def name(self) -> str:
        return "zoom_in"

    def execute(self, state: dict[str, Any]) -> ToolResult:
        time.sleep(self._latency_ms / 1000.0)
        return ToolResult(
            tool_name=self.name,
            observation="Zoomed into region of interest",
            latency_ms=self._latency_ms,
        )


class SimulatedCrop(PerceptionTool):
    """Simulated crop tool."""

    def __init__(self, latency_ms: float = 30.0) -> None:
        self._latency_ms = latency_ms

    @property
    def name(self) -> str:
        return "crop"

    def execute(self, state: dict[str, Any]) -> ToolResult:
        time.sleep(self._latency_ms / 1000.0)
        return ToolResult(
            tool_name=self.name,
            observation="Cropped region extracted",
            latency_ms=self._latency_ms,
        )


class SimulatedOCR(PerceptionTool):
    """Simulated OCR tool."""

    def __init__(self, latency_ms: float = 80.0) -> None:
        self._latency_ms = latency_ms

    @property
    def name(self) -> str:
        return "ocr"

    def execute(self, state: dict[str, Any]) -> ToolResult:
        time.sleep(self._latency_ms / 1000.0)
        return ToolResult(
            tool_name=self.name,
            observation="Text recognized from image region",
            latency_ms=self._latency_ms,
        )
