# SpecEyes: Accelerating Agentic Multimodal LLMs via Speculative Perception and Planning

An unofficial implementation of the SpecEyes framework from the paper
"SpecEyes: Accelerating Agentic Multimodal LLMs via Speculative Perception and Planning"
([arXiv: 2603.23483](https://arxiv.org/abs/2603.23483)).

## What This Project Implements

This project implements the core algorithmic components of SpecEyes:

- **Answer Separability Score** (Eq. 12): A scale-invariant confidence metric that measures the decision margin between the top prediction and its competitors using top-K logits
- **Four Aggregation Strategies** (Eqs. 11, 13): `log` (geometric mean softmax), `mean`, `min` (default, worst-case guard), and `bottom` (bottom-r fraction)
- **Cognitive Gating** (Eq. 7): Threshold-based accept/reject mechanism for speculative answers
- **Four-Phase Pipeline**: Phase I (tool-use judgment), Phase II (speculative prediction), Phase III (confidence switching), Phase IV (agentic fallback)
- **Heterogeneous Parallel Funnel**: Batch serving simulation with throughput speedup modeling (Eqs. 9, 16)
- **Simulated Models**: Abstract interfaces and simulated implementations for testing without GPU/model weights

## Relation to the Original Paper

This is a **structural and algorithmic reimplementation**. It reproduces the mathematical formulas, pipeline logic, and serving architecture described in the paper. It uses simulated models and synthetic logits rather than actual MLLMs (DeepEyes, Thyme, Qwen3-VL-2B), so it does not reproduce the empirical benchmark results from Table 1.

## What Is Included / Intentionally Omitted

**Included:**
- All core algorithms (separability score, gating, pipeline routing)
- Theoretical throughput modeling matching the paper's equations
- 47 unit tests covering all components
- Demo script with simulated end-to-end execution

**Intentionally omitted:**
- Actual MLLM inference (requires GPU + model weights)
- Benchmark evaluation on V*, HR-Bench, POPE (requires datasets)
- Real image processing and visual tool invocation
- Production GPU serving infrastructure

## Project Structure

```
speceyes/
  __init__.py          # Package exports
  types.py             # Data classes (Query, Answer, PipelineResult, etc.)
  separability.py      # Answer separability score (S_sep) computation
  gating.py            # Cognitive gating mechanism
  models.py            # Abstract + simulated model interfaces
  tools.py             # Abstract + simulated perception tools
  pipeline.py          # Four-phase pipeline orchestrator
  serving.py           # Heterogeneous parallel funnel + throughput modeling
tests/
  test_separability.py # Tests for separability computation
  test_gating.py       # Tests for cognitive gating
  test_pipeline.py     # Tests for pipeline routing
  test_serving.py      # Tests for throughput modeling
examples/
  demo.py              # End-to-end demonstration
docs/
  plan.md              # Implementation plan
  assumptions.md       # Assumptions and limitations
  review.md            # Post-implementation review
```

## Requirements

- Python >= 3.10
- NumPy >= 1.24.0

Dev dependencies: pytest, ruff, mypy

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Usage

```python
from speceyes import (
    CognitiveGate,
    SimulatedAgenticModel,
    SimulatedSmallModel,
    SpecEyesPipeline,
    Query,
)

# Create models
small = SimulatedSmallModel(vocab_size=32000, confidence=0.8, seed=42)
agentic = SimulatedAgenticModel(tool_necessity_prob=0.2, seed=42)

# Create cognitive gate with min aggregation (paper's recommended default)
gate = CognitiveGate(threshold=0.97, strategy="min", k=64)

# Build pipeline
pipeline = SpecEyesPipeline(small, agentic, gate)

# Process a query
query = Query(query_id="q1", question="What color is the car?")
result = pipeline.process_query(query)

print(f"Routing: {result.routing.value}")
print(f"Answer: {result.answer.text}")
print(f"Separability: {result.separability_score}")
print(f"Latency: {result.latency_ms:.1f}ms")
```

### Throughput Analysis

```python
from speceyes import compute_theoretical_speedup, compute_expected_latency, LatencyConfig

# Paper's average: beta=0.8 (screening ratio), alpha=0.71 (acceptance rate)
speedup = compute_theoretical_speedup(0.8, 0.71)
print(f"Theoretical speedup: {speedup:.2f}x")  # ~2.31x

config = LatencyConfig(judgment_ms=10, small_model_ms=20, agentic_step_ms=150, agentic_depth=3)
latency = compute_expected_latency(0.8, 0.71, config)
print(f"Expected latency: {latency:.0f}ms")
```

## Example

Run the full demonstration:

```bash
python examples/demo.py
```

This shows: separability score computation, pipeline routing decisions, throughput speedup analysis, and batch serving simulation.

## Testing

```bash
pytest tests/ -v
```

All 47 tests should pass, covering:
- Token-level and answer-level separability computation
- Scale invariance of the separability metric
- Cognitive gating decisions at various thresholds
- Pipeline routing through all four phases
- Theoretical throughput speedup formulas (Eqs. 9, 16)

## Limitations

- Uses simulated models with synthetic logits; real MLLM logit distributions may differ
- Pipeline simulation is sequential; real deployment would parallelize Phases I and II across the batch
- Threshold tau must be manually set; the paper calibrates it per-benchmark using a small held-out set
- No real image processing or visual perception tools
- Cannot reproduce the paper's empirical speedup (1.1-3.35x) or accuracy results without actual models and benchmarks

## Future Work

- Integration with real MLLMs (e.g., Qwen3-VL-2B as M_S, DeepEyes/Thyme as M_L)
- Multi-depth speculation (D=1,2,...,n) as suggested in the paper's future work
- Automatic threshold calibration from held-out validation data
- Async batch processing for true parallel Phase I + Phase II execution

## Disclaimer

This is an **unofficial implementation** created for educational and research purposes.
It is not affiliated with the original authors. See the original paper for authoritative details:
[arXiv: 2603.23483](https://arxiv.org/abs/2603.23483).
