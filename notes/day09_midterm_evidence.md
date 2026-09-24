# Day 9 Mid-Term Evidence

## Learned VLA Execution

Pretrained SmolVLA was successfully integrated with
LIBERO using a persistent cross-environment inference
bridge.

The learned policy generated actions from genuine
two-camera LIBERO observations and robot state.

A genuine learned action was executed in the simulator
and produced a measurable end-effector displacement.

## Closed-Loop Control

A five-step genuine closed-loop learned-policy rollout
was successfully completed.

Results:

- 5 learned control steps
- 11.2186 s mean CPU inference time
- 0.0758 s inference-time standard deviation
- 0.02565 m net EEF displacement
- 0.02657 m EEF trajectory path length
- 3 bounded action components
- task success not achieved within the short rollout

The short rollout was an engineering and feasibility
experiment rather than a benchmark success-rate test.

## Deterministic Experimental Control

SmolVLA's flow-matching action generation was found to
use explicit sampling noise.

A fixed-noise control experiment demonstrated exact
action reproducibility:

same observation + same noise:
action L2 difference = 0.0

same observation + different noise:
action L2 difference = 0.19028

different observation + same noise:
action L2 difference = 0.03365

The experiment demonstrates that sampling stochasticity
must be controlled during paired causal action
comparisons.

Future factual and counterfactual reasoning conditions
will therefore use identical sampling noise.

## Scope of Current Results

These results establish:

- genuine learned VLA inference;
- genuine simulator action execution;
- persistent closed-loop learned control;
- reproducible sampling control.

They do not yet establish:

- benchmark-level task success;
- explicit reasoning conditioning;
- causal reasoning-action faithfulness improvement.

Those components remain part of the next experimental
phase.
