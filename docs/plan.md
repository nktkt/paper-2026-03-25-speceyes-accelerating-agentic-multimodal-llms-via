# SpecEyes Implementation Plan

## Summary

**Paper**: SpecEyes: Accelerating Agentic Multimodal LLMs via Speculative Perception and Planning
**Paper ID**: 2603.23483

SpecEyes is an agentic-level speculative acceleration framework for multimodal LLMs. The core insight is that a lightweight, tool-free MLLM can serve as a speculative planner to predict execution trajectories, enabling early termination of expensive tool chains without sacrificing accuracy.

The framework has three key components:
1. **Four-phase speculative pipeline**: Heuristic tool-use judgment -> Speculative prediction -> Confidence switching -> Agentic fallback
2. **Cognitive gating via Answer Separability**: A scale-invariant metric (S_sep) that measures the competitive margin among top-K logits to decide when to trust the small model
3. **Heterogeneous parallel funnel**: Exploits stateless concurrency of the small model to mask stateful serial execution of the large model

## MVP Scope

### In scope (what we implement)
- Answer separability score computation (S_sep) with all four aggregation strategies (log, mean, min, bottom)
- Token-level separability calculation (Eq. 12)
- Cognitive gating mechanism with configurable threshold tau
- Four-phase pipeline orchestrator (Phase I-IV routing logic)
- Heterogeneous parallel funnel serving simulation
- Throughput/latency modeling (Eqs. 9, 16)
- Abstract model interfaces (AgenticModel, SmallModel) with simulated implementations for testing
- Simulated tool-use environment for demonstration
- Unit tests for all algorithmic components

### Out of scope (see assumptions.md)
- Actual DeepEyes/Thyme model inference (requires specific checkpoints + GPU)
- Actual Qwen3-VL-2B inference (requires model weights + GPU)
- V*, HR-Bench, POPE benchmark evaluation
- Real image processing and visual tool invocation
- GPU-level serving optimization

## Architecture

```
speceyes/
  __init__.py          - Package exports
  separability.py      - Answer separability score (S_sep) computation
  gating.py            - Cognitive gating mechanism (Phase III)
  pipeline.py          - Four-phase pipeline orchestrator
  serving.py           - Heterogeneous parallel funnel simulation
  models.py            - Abstract model interfaces + simulated implementations
  tools.py             - Abstract tool interface + simulated tools
  types.py             - Data classes and type definitions
```

## File Plan

| File | Purpose |
|------|---------|
| `speceyes/__init__.py` | Package exports |
| `speceyes/types.py` | Query, Answer, LogitVector, PipelineResult data classes |
| `speceyes/separability.py` | Token-level S_sep, aggregation strategies (log, mean, min, bottom) |
| `speceyes/gating.py` | CognitiveGate class: threshold-based accept/reject |
| `speceyes/models.py` | Abstract AgenticModel, SmallModel; SimulatedAgenticModel, SimulatedSmallModel |
| `speceyes/tools.py` | Abstract PerceptionTool; simulated ZoomIn, Crop, OCR tools |
| `speceyes/pipeline.py` | SpecEyesPipeline: four-phase orchestration |
| `speceyes/serving.py` | HeterogeneousParallelFunnel: batch serving simulation with throughput metrics |
| `tests/test_separability.py` | Unit tests for separability score computation |
| `tests/test_gating.py` | Unit tests for cognitive gating |
| `tests/test_pipeline.py` | Unit tests for pipeline routing logic |
| `tests/test_serving.py` | Unit tests for serving throughput simulation |
| `examples/demo.py` | End-to-end demonstration with simulated models |
| `docs/plan.md` | This file |
| `docs/assumptions.md` | Assumptions and limitations |
| `docs/review.md` | Post-implementation review |
| `pyproject.toml` | Project metadata and dependencies |

## Test Plan

1. **Separability tests**: Verify S_sep computation for known logit distributions; test all 4 aggregation strategies; edge cases (uniform logits, single dominant logit)
2. **Gating tests**: Verify accept/reject decisions at various thresholds; boundary conditions
3. **Pipeline tests**: Verify correct routing through 4 phases; verify tool-free queries bypass agentic model; verify low-confidence queries fall back
4. **Serving tests**: Verify throughput speedup formula matches theory (Eq. 16); batch size effects

## Risks

- Simulated models may not capture the nuances of real MLLM logit distributions
- The paper uses specific prompt templates for Phase I judgment that we cannot fully reproduce without the actual models
- Answer separability thresholds are benchmark-specific; our simulated thresholds may not transfer

## Explicit Non-Goals

- Full reproduction of Table 1 results
- Training or fine-tuning any models
- Real image/vision processing
- Production-grade GPU serving infrastructure
- Benchmark dataset downloading or evaluation
