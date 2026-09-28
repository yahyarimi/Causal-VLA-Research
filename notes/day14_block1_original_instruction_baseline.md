# September 29 — Block 1
## Reproducible Real-Checkpoint Original-Instruction Baseline

### Objective

Establish an independently verified pretrained SmolVLA baseline
before integrating the separately trainable reasoning adapter.

### Experimental configuration

- Checkpoint: existing local pretrained SmolVLA LIBERO checkpoint.
- Observation: archived LIBERO-Spatial task-0 state-0.
- Instruction: original archived LIBERO task instruction only.
- Reasoning fields compiled into instruction: no.
- Reasoning adapter attached: no.
- Noise: archived seed 20260925, shape (1, 50, 32).
- Execution: CPU, bfloat16 autocast.
- Inference interface: SmolVLAPolicy.select_action.
- Reported prediction: first seven-dimensional action only.

The existing LIBERO observation and policy preprocessing pipeline
was reused.

The historical reasoning-compiled factual action is not used
as the numerical reference for this original-instruction experiment.

### Results

The actual checkpoint loaded successfully.

Two independently preprocessed and reset predictions produced
exactly identical normalized first-action vectors and exactly
identical postprocessed first-action vectors.

The original instruction occupied 20 active tokens.

The normalized reference action is:

[-0.2154557704925537, 0.10705256462097168,
 0.44999903440475464, -0.06020498275756836,
 -0.3439573049545288, 0.04145050048828125,
 -0.9463021755218506]

The recorded checkpoint weight-file fingerprint was unchanged
across the baseline execution.

### Independent verification

A separate verifier reopened the archived observation,
noise archive, checkpoint weight file, and newly saved report.

It independently recomputed source-file, source-array, and
saved action-vector fingerprints.

Four deliberately invalid in-memory report mutations were
rejected:

1. Modified noise fingerprint.
2. Modified action with unchanged fingerprint.
3. Incorrect claim that an adapter was attached.
4. Incorrect claim that a full action chunk was reported.

The independent verifier did not perform additional model
inference or adapter training.

### Scientific interpretation

This establishes a repeatable original-instruction,
fixed-observation, fixed-noise, first-action reference for
subsequent real-checkpoint adapter integration.

It does not demonstrate reasoning-action faithfulness,
learned conditioning, robotic task success, or generalization.

The subsequent zero-initialized adapter experiment must use
identical original instruction, observation preprocessing,
noise, device, and precision settings.

### Evidence

- experiments/day14/01_real_checkpoint_baseline.py
- experiments/day14/02_verify_real_checkpoint_baseline.py
- outputs/day14/01_real_checkpoint_baseline.json
- outputs/day14/01_real_checkpoint_baseline.txt
- outputs/day14/02_real_checkpoint_baseline_verification.txt
