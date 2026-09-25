# September 25 Catch-Up — Block 1
## Multi-State Fixed-Noise SmolVLA Baseline

Execution date: 2026-09-26

### Objective

Extend the single-state fixed-noise control experiment to multiple
LIBERO-Spatial initial states and quantify:

1. deterministic reproducibility under identical observation and noise;
2. action sensitivity to flow-matching sampling noise;
3. action variation across physical initial states under shared noise.

### Experimental setup

- Benchmark: LIBERO-Spatial
- Task ID: 0
- Initial states: 0, 1, 2, 3, 4
- Policy: pretrained HuggingFaceVLA/smolvla_libero
- Device: CPU
- Action dimension: 7
- Flow-matching noise tensor: (1, 50, 32)
- Fixed noise seed: 20260924
- Alternate noise seed: 20260925
- Total model inferences: 15
- Simulator actions executed: 0

For each state:

- A1 = observation + fixed noise
- A2 = same observation + same fixed noise
- B = same observation + alternate noise

### Reproducibility result

All five states reproduced exactly under identical observation and
identical explicitly supplied flow-matching noise.

Fixed-noise reproducibility: 5/5 PASS

This provides empirical support for using explicit fixed noise as an
experimental control in subsequent paired causal comparisons.

### Sampling-noise sensitivity

Action L2 difference between A1 and B:

- Mean: 0.2244174957
- Population standard deviation: 0.0181541067
- Minimum: 0.1992931068
- Maximum: 0.2537728548

### Cross-state variation under fixed noise

Pairwise action L2 across the five different initial states while
holding the flow-matching noise fixed:

- Mean: 0.1155330740
- Population standard deviation: 0.0396071421
- Minimum: 0.0686557814
- Maximum: 0.1968863308
- Pair count: 10

For this five-state experiment, the mean sampling-noise-induced action
difference was approximately 1.94 times the mean cross-state action
difference measured under fixed noise.

This is a result for this task, checkpoint, state sample, and selected
noise tensors only. It is not yet a general population-level claim
about SmolVLA.

### Inference latency

Across 15 CPU inferences:

- Mean: 11.3513808038 s
- Population standard deviation: 0.1989992764 s

### Rendering caveat

The Day-10 reconstruction reproduced the robot physical state exactly
for state 0, including EEF position, quaternion, and gripper state, but
the rendered RGB images were not bit-identical to the Day-8/Day-9
renderings.

Therefore, cross-session RGB bit-exact reproducibility is not assumed.

All paired comparisons in this block used the same archived observation
artifact within each pair, so cross-session renderer variation could
not contaminate the fixed-noise comparison.

### Scientific interpretation

The experiment demonstrates that SmolVLA action sampling can introduce
substantial action variation when the flow-matching noise changes.

Therefore future reasoning-intervention comparisons must explicitly
hold sampling noise fixed. Otherwise stochastic action variation could
be incorrectly attributed to the reasoning intervention.

This experiment is a stochastic-control and learned-baseline result.
It is not itself a causal reasoning-faithfulness test because SmolVLA
does not yet receive an independently manipulable explicit reasoning
state.
