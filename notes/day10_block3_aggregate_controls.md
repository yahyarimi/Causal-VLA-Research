# September 25 Catch-Up — Block 3
## Aggregate Baseline and Experimental-Control Analysis

Execution date: 2026-09-26

### Objective

Consolidate the verified Block 1 fixed-noise learned baseline and
Block 2 seeded closed-loop evaluation, and test whether offline
archived-observation inference agrees exactly with live closed-loop
inference under identical inputs and explicit sampling noise.

### Cross-pipeline reproducibility

For all five LIBERO-Spatial initial states, the Block 1 fixed-noise
offline action was compared against the first Block 2 live closed-loop
action.

Results:

- States compared: 5
- Exact first-action matches: 5/5
- Maximum absolute action difference: 0.0
- Maximum action L2 difference: 0.0

Therefore, under identical observation and identical explicit
flow-matching noise, the archived-observation inference pathway and
the live closed-loop inference bridge produced exactly identical
SmolVLA actions.

### Fixed-noise reproducibility

- Fixed-noise repeat states: 5/5 PASS

This confirms deterministic reproducibility when observation and
flow-matching noise are explicitly held fixed.

### Sampling-noise versus cross-state variation

Sampling-noise action L2:

- Mean: 0.2244174957

Cross-state action L2 under shared fixed noise:

- Mean: 0.1155330740

Measured ratio:

- Sampling-noise mean / cross-state mean:
  1.9424523902

For this task, five-state sample, checkpoint, and selected noise
tensors, sampling-noise variation was approximately 1.94 times the
mean pairwise cross-state variation measured under fixed noise.

This result must not be generalized beyond the present experimental
scope without broader state, task, and noise sampling.

### Closed-loop physical motion

- Learned actions executed: 25
- Steps with measurable EEF motion: 25/25

All learned control decisions produced measurable physical robot
motion in the simulator.

### Action clipping

- Total action components: 175
- Clipped components: 14
- Component clipping rate: 0.08

- Learned control steps: 25
- Steps with at least one clipped component: 14
- Step clipping rate: 0.56

Raw model actions remain separately recorded from executed
environment actions.

### Trajectory efficiency

Mean trajectory path efficiency:

- 0.9354584182

Path efficiency is defined as net EEF displacement divided by
trajectory path length for each five-step state rollout.

### Inference latency

Offline fixed-noise inference:

- Mean: 11.3513808038 s

Closed-loop inference:

- Mean: 11.4754214344 s

Difference:

- 0.1240406306 s

### Experimental-control conclusion

The following experimental chain has now been validated:

saved LIBERO observation
-> offline SmolVLA inference
-> live closed-loop SmolVLA bridge
-> simulator action execution

Under identical observation and explicitly controlled flow-matching
noise, offline and live inference produced exactly the same first
action in all five tested states.

This gives a controlled foundation for future paired reasoning
interventions.

### Scientific scope

This block is an experimental-control and baseline analysis.

It is NOT a causal reasoning-faithfulness experiment because the
policy has not yet received or been tested with an independently
manipulable explicit reasoning state.

Block 3 result: PASS.
