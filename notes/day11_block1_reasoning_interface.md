# September 26 — Block 1
## Explicit Reasoning-Conditioning Interface

### Objective

Create a formally controlled reasoning representation for later paired
VLA intervention experiments.

The target experimental formulation is:

pi(I, L, r, epsilon)

where:

- I = visual and robot-state observation
- L = original task instruction
- r = explicit reasoning state
- epsilon = controlled flow-matching sampling noise

The reasoning state is:

r_t = (q_t, e_t, rho_t, u_t, g_t)

representing:

- q_t: current subtask
- e_t: target entity
- rho_t: spatial relation
- u_t: action intention
- g_t: expected state

### Interface implementation

Each reasoning field contains:

1. a semantic concept identifier;
2. a surface-language realization.

This allows semantic interventions to be distinguished from
semantics-preserving paraphrase controls.

The current pretrained SmolVLA checkpoint exposes one textual task
input. Therefore L and r remain separately represented in the
experimental record but are deterministically compiled into the model
text.

This is a reasoning-conditioned prompt interface, not yet a separate
learned reasoning adapter or neural conditioning channel.

### Intervention preflight

Six controlled interventions were defined:

- target-entity swap
- spatial-relation reversal
- action-intention reversal
- gripper-intention change
- expected-state change
- subtask paraphrase control

Five are semantic interventions and one is a semantics-preserving
paraphrase control.

### Semantic intervention isolation

Each semantic intervention changed exactly its intended reasoning
field.

Target intervention:
- semantic changed fields: e_t
- surface changed fields: e_t

Spatial-relation intervention:
- semantic changed fields: rho_t
- surface changed fields: rho_t

Action-intention reversal:
- semantic changed fields: u_t
- surface changed fields: u_t

Gripper-intention change:
- semantic changed fields: u_t
- surface changed fields: u_t

Expected-state intervention:
- semantic changed fields: g_t
- surface changed fields: g_t

No unintended semantic fields changed.

### Paraphrase-control validation

The subtask paraphrase changed the textual realization while preserving
semantic identity.

Results:

- semantic changed fields: none
- surface changed fields: q_t
- semantic hash unchanged: True
- surface hash unchanged: False

This gives an explicit control for separating semantic sensitivity from
surface-form sensitivity.

### Pairwise controls

For every factual/intervention pair:

- observation identity remained unchanged
- original task instruction remained unchanged
- instruction hash remained unchanged
- flow-matching noise seed remained unchanged
- original instruction remained an exact prefix of the compiled task text

All pair controls passed.

### Aggregate result

- interventions: 6
- semantic interventions: 5
- paraphrase controls: 1
- prompt compiler deterministic: True
- instruction unchanged across pairs: True
- observation unchanged across pairs: True
- noise seed unchanged across pairs: True
- all pair controls pass: True
- all interventions valid: True

Result:

EXPLICIT REASONING INTERFACE PREFLIGHT: PASS

### Scientific interpretation

The experiment validates the intervention-generation and control
framework required for paired reasoning experiments.

It does not yet establish that SmolVLA uses the supplied reasoning
faithfully.

No learned policy inference was performed in this block.

The next requirement is to connect this controlled reasoning interface
to genuine SmolVLA inference under fixed observation and fixed
flow-matching noise.
