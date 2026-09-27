# September 28 — Block 2
## Revised Reasoning-Intervention and Control Protocol (v2)

Status: Historical-condition registry and independent rejection tests passed. New prompts, semantic review, and scene validation remain pending.

### Experimental interface

Current pretrained diagnostic interface:

    a = pi_pretrained(I, C(L, r), epsilon)

where C compiles the researcher-defined reasoning tuple into the
ordinary task-text input.

This is not yet an independently learned reasoning-conditioning
architecture.

### A. Atomic diagnostic intervention

- Preserve the archived observation and original task instruction.
- Preserve the sampling-noise tensor within each action pair.
- Edit exactly one reasoning field.
- Identify the changed field explicitly.
- Record whether the edit contradicts the unchanged instruction
  or another reasoning field.
- Treat the result as prompt sensitivity, not proof of isolated
  intervention on an internal learned causal variable.

The gripper-intention intervention modifies the gripper-related
portion of u_t. It is not a sixth reasoning field.

### B. Coherent coupled intervention

- Identify all instruction and reasoning fields that must change.
- Construct a consistent alternative task description.
- Independently review target existence and spatial relations
  against the archived observation.
- Distinguish language-level coherence from physical feasibility.
- Do not classify an alternative as scene-valid merely because its
  text is grammatically consistent.
- Match archived observation and sampling noise when the comparison
  is designed to isolate conditioning effects.

No coherent coupled candidate is approved or evaluated yet.

### C. Meaning-preserving lexical control

A candidate must pass separate checks for:

1. Intended meaning preservation by independent review.
2. Correct grammatical and task-context interpretation.
3. Expected field localization.
4. Tokenization visibility without truncation.
5. Recorded active token count and changed token positions.

Matching token count or concept ID alone is insufficient.

Lexical candidates remain provisional until these checks pass.

### D. Ambiguous or meaning-changing lexical probe

Retain such prompts as diagnostic conditions, but do not include
them in the primary meaning-preserving control aggregate.

The historical "ready gripping" condition is flagged because it
may describe an ongoing grip instead of readiness to grasp.

Historical observations and analyses must remain unchanged.

### E. Statistical and action-level interpretation

- Use paired differences within identical observation/noise groups.
- Record results by seed, state, field and control type.
- Preserve separate translation, rotation and seventh-component
  measurements.
- Do not infer physical opening/closing from the seventh-component
  sign until the simulator controller convention is verified.
- Do not infer target-relative correctness from action L2 alone.
- Do not treat repeated noise seeds from five states of one task
  as independently sampled robotics-task populations.

### Required implementation gates

The new protocol validator must verify:

- Unique condition identifiers and explicit intervention families.
- Exactly one changed reasoning field for atomic conditions.
- Explicit changed-field declarations for coupled conditions.
- A recorded contradiction/coherence assessment.
- Separate semantic-review status for lexical candidates.
- Actual model text and tokenizer visibility for new prompts.
- No approval based solely on semantic hashes or token count.
- No rewriting of archived September 26–27 experiment artifacts.

The next CPU inference run is prohibited until the revised prompt
registry and tokenizer audit both pass.

### Source-of-truth policy

Reuse the definitions and compiler from src/reasoning rather than
copying their implementation into an unrelated second schema.


### September 28 implementation and verification result

Created a versioned registry of 13 existing experimental conditions.

The registry contains five atomic semantic interventions, four
provisional lexical candidates, one ambiguous lexical probe, the
original unmatched paraphrase, the factual condition, and its
exact-repeat control.

All archived tokenizer records were inspected. The historical
audit reports null positional change counts when token tensor
shapes differ. The registry now preserves those null values
instead of attempting to convert them into integers.

The first execution failure was retained for traceability.

The corrected registry builder passed, and a separate saved-artifact
validator passed seven deliberately invalid-input rejection tests.

The registry records the existing tokenization evidence. It does
not represent fresh tokenization of new candidate prompts.

No model weights were loaded, no new inference was performed,
and no simulator actions were executed.

Neither independent paraphrase approval nor scene-valid coherent
intervention approval has been achieved.

Evidence:

- experiments/day13/01_build_protocol_v2_registry.py
- experiments/day13/02_verify_protocol_v2_registry.py
- outputs/day13/02_protocol_v2_initial_failure.txt
- outputs/day13/02_protocol_v2_historical_registry.json
- outputs/day13/02_protocol_v2_historical_registry.txt
- outputs/day13/03_protocol_v2_independent_verification.txt
