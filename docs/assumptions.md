# Assumptions and Limitations

## Environment Constraints

1. **No GPU available**: This implementation runs on CPU only. The paper's experiments use NVIDIA A100 40GB GPUs.
2. **No model weights**: We do not have access to Qwen3-VL-2B, DeepEyes, or Thyme model checkpoints.
3. **No benchmark datasets**: V*, HR-Bench, and POPE datasets are not downloaded or used.

## Implementation Assumptions

1. **Simulated logits**: We generate synthetic logit vectors to test the answer separability score. Real model logit distributions may differ.
2. **Simulated tool latency**: Tool execution costs (c_tool) are modeled as configurable delays rather than actual image processing operations.
3. **Simulated LLM inference**: LLM inference costs (c_llm, c_S) are modeled as time delays.
4. **Phase I judgment**: The heuristic tool-use judgment (Eq. 5) is simulated as a configurable probability rather than actual model inference.

## Key Paper Parameters Reproduced

- K = 64 (top-K logits for separability computation)
- epsilon = 1e-6 (numerical stability constant)
- r = 0.2 (bottom fraction for bottom aggregation)
- Aggregation strategies: log (geometric mean softmax), mean, min, bottom
- Sigmoid normalization for aggregated scores

## What This Implementation Demonstrates

- Correct computation of the answer separability score (Eq. 12)
- All four aggregation strategies (Eq. 11, 13)
- The cognitive gating decision logic (Eq. 7)
- Four-phase pipeline routing (Phase I-IV)
- Theoretical throughput speedup modeling (Eqs. 9, 16)
- The "heterogeneous parallel funnel" concept via simulation

## What This Implementation Does NOT Demonstrate

- Actual accuracy improvements on real benchmarks
- Real wall-clock speedup with GPU inference
- Visual perception tool invocation on real images
- Model-specific prompt engineering for Phase I judgment
- Actual logit distributions from Qwen3-VL-2B

## Unverified Claims

- The paper claims 1.1-3.35x speedup; our simulation can reproduce the theoretical formula but not the empirical result
- The paper claims accuracy improvement up to +6.7%; this requires actual model evaluation
- The "min" aggregation being best is validated only theoretically in our implementation
