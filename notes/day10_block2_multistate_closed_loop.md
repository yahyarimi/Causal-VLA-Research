# September 25 Catch-Up — Block 2
## Multi-State Seeded Closed-Loop SmolVLA Evaluation

Execution date: 2026-09-26

### Objective

Extend the previous single-state learned closed-loop feasibility test to
multiple LIBERO-Spatial initial states while explicitly controlling
SmolVLA flow-matching noise at corresponding control steps.

### Experimental setup

- Benchmark: LIBERO-Spatial
- Task ID: 0
- Initial states: 0, 1, 2, 3, 4
- Maximum learned actions per state: 5
- Total learned actions executed: 25
- Policy: pretrained HuggingFaceVLA/smolvla_libero
- Inference device: CPU
- Noise seeds by control step:
  - 20260924
  - 20260925
  - 20260926
  - 20260927
  - 20260928

Each corresponding control step across the five initial states used the
same explicit flow-matching noise tensor.

### Reconstruction validation

All five physical initial states reproduced successfully.

Within this execution session, the initial agent-view and wrist-camera
hashes also matched the Block 1 observation artifacts for every state.

### Closed-loop result

- Initial states evaluated: 5
- Learned actions executed: 25
- Successful states within five-step horizon: 0
- Short-horizon task success rate: 0.0

The zero success count must not be interpreted as full benchmark task
performance because every rollout was deliberately limited to five
learned actions.

### Motion statistics

Across 25 learned simulator actions:

- Mean EEF step displacement:
  0.0039014554 m

Across the five trajectories:

- Mean trajectory path length:
  0.0195072771 m

- Mean net EEF displacement:
  0.0183318629 m

The learned controller therefore produced measurable physical motion in
closed loop across all evaluated initial states.

### Inference latency

Across 25 CPU policy decisions:

- Mean:
  11.4754214344 s

- Population standard deviation:
  0.1476091328 s

### Action clipping

Total action components clipped to the verified LIBERO action bounds:

- 14 components across 25 actions

Raw model actions and executed environment actions remain conceptually
distinct in the evaluation protocol.

### Stochastic-control validation

Corresponding control steps across the five states were verified to use
identical explicitly generated flow-matching noise tensors.

Result:

- Corresponding noise tensors consistent across states: PASS

This prevents arbitrary differences in sampling noise from being an
uncontrolled source of variation across the multi-state baseline.

### Scientific interpretation

This block establishes a reproducible multi-state short-horizon
closed-loop learned-policy baseline.

It demonstrates that:

1. pretrained SmolVLA can be repeatedly connected to LIBERO in closed
   loop;
2. the policy generates measurable robot motion across multiple initial
   conditions;
3. explicit flow-matching noise can be synchronized across corresponding
   control steps;
4. CPU inference latency is stable over a larger sample of policy calls.

This is NOT a causal reasoning-faithfulness result.

No independently manipulable reasoning variable was supplied to the
policy. The experiment therefore serves as the learned baseline and
experimental-control foundation for the later causal reasoning tests.
