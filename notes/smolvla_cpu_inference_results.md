# Preliminary Learned VLA Feasibility Results

## Experimental Objective

To establish a computationally feasible learned
Vision-Language-Action baseline under limited
local GPU resources.

## Experimental Setup

A pretrained SmolVLA checkpoint containing
604,934,176 parameters was evaluated using
a genuine observation from LIBERO-Spatial.

The experiment used two RGB camera observations,
an eight-dimensional robot state, and a natural
language manipulation instruction.

The checkpoint's original preprocessing,
normalization and action-postprocessing
components were preserved.

## Preliminary Results

The pretrained checkpoint was successfully restored
on CPU using strict parameter validation.

A genuine seven-dimensional action was generated.

Measured results:

- Model loading: 10.303 seconds
- First inference: 11.447 seconds
- Peak process memory: 3.439 GiB

These results demonstrate that the pretrained
SmolVLA model can execute inference locally
without external GPU resources.

## Limitations

The preliminary experiment evaluated one
observation and generated one action.

No action was executed in the simulator.

Consequently, these results do not establish
robotic manipulation performance, benchmark
task success, or causal reasoning-action
faithfulness.

The recorded inference latency represents one
first-call measurement rather than an aggregate
performance estimate.

Further experiments will evaluate closed-loop
control, repeated inference, computational
efficiency and controlled reasoning interventions.
