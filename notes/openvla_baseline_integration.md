# OpenVLA Baseline Integration and Remote-Execution Protocol

## Date
21 September 2026

## Thesis
Improving Causal Reasoning–Action Faithfulness in Vision–Language–Action Models for Robotic Manipulation

---

## 1. Objective

Integrate the standard OpenVLA baseline into the thesis policy and
evaluation architecture without loading the 7B checkpoint on the local
4 GB laptop GPU.

The required baseline interface is:

(I, L) -> OpenVLA -> action -> LIBERO

The standard OpenVLA baseline does not receive an explicit reasoning
variable.

---

## 2. Reproducible Source Revision

OpenVLA commit:

c8f03f48af692657d3060c19588038c7220e9af9

The integration was designed against the exact source-level API of this
revision rather than assumptions from a different OpenVLA version.

---

## 3. Local Compute Audit

Local GPU:

NVIDIA GeForce RTX 3050 Laptop GPU

Usable VRAM reported by PyTorch:

approximately 3.68 GiB

BF16 support:

True

The machine is suitable for:

- LIBERO simulation
- preprocessing
- policy-interface development
- source inspection
- experiment infrastructure
- metric computation
- reporting

The full OpenVLA-7B checkpoint is not loaded locally.

---

## 4. Exact OpenVLA Runtime Contract

The pinned OpenVLA loader accesses:

- cfg.pretrained_checkpoint
- cfg.load_in_8bit
- cfg.load_in_4bit

The generic action path additionally uses:

- cfg.model_family
- cfg.unnorm_key
- cfg.center_crop

Official LIBERO evaluation defaults include:

model_family:
openvla

center_crop:
True

task_suite_name:
libero_spatial

num_steps_wait:
10

seed:
7

---

## 5. Model Loading

The pinned get_vla() function loads OpenVLA using:

AutoModelForVision2Seq.from_pretrained(...)

with:

torch_dtype = torch.bfloat16

and:

attn_implementation = flash_attention_2

unless quantized loading is selected.

For ordinary BF16 loading, the model is subsequently moved to the
configured CUDA device.

---

## 6. Dataset Statistics

For local fine-tuned checkpoints, get_vla() searches for:

dataset_statistics.json

inside the checkpoint directory.

These statistics provide the action normalization information required
for predict_action() unnormalization.

The remote runner explicitly validates the requested action
unnormalization key.

For LIBERO-Spatial, the first requested key is:

libero_spatial

with possible fallback:

libero_spatial_no_noops

The resolved key must exist before learned baseline evaluation is
accepted.

---

## 7. OpenVLA Policy Adapter

Implemented:

src/policies/openvla_policy.py

The adapter separates:

raw OpenVLA model action

from:

final LIBERO environment action

The first six action dimensions are preserved after OpenVLA has decoded
and unnormalized them.

The gripper is passed through the official OpenVLA evaluation helpers:

normalize_gripper_action(..., binarize=True)

followed by:

invert_gripper_action(...)

The final LIBERO convention is:

-1 = open

+1 = close

---

## 8. Local Adapter Validation

No checkpoint was loaded.

Synthetic dataset-style OPEN gripper:

approximately 0.9961

became:

-1

in LIBERO convention.

Synthetic dataset-style CLOSE gripper:

0

became:

+1

in LIBERO convention.

All first six action dimensions were preserved.

The baseline policy also rejects explicit reasoning input, ensuring the
standard OpenVLA baseline remains:

pi(I, L)

rather than:

pi(I, L, r)

---

## 9. Official Inference Contract Validation

The actual pinned get_vla_action() helper was exercised using a fake
processor and fake model object.

Verified:

exact standard OpenVLA prompt formatting

image size:
224 x 224

image mode:
RGB

processor dtype:
torch.bfloat16

unnorm key:
libero_spatial

generation:
do_sample = False

The only component replaced in this validation was the expensive 7B
model computation.

---

## 10. Evaluator Compatibility

The OpenVLAPolicy adapter was connected directly to:

real LIBERO simulation

and:

the canonical 31-field TrialRecord schema.

A fake raw model action containing positive X motion and an OPEN gripper
was converted and executed.

Measured end-effector displacement:

dx = approximately +0.009896 m

The positive X physical response confirms:

OpenVLA-style model action
->
policy adapter
->
LIBERO
->
physical response
->
TrialRecord

is operational.

This is an architecture test, not learned-model performance.

---

## 11. Remote Execution Runner

Implemented:

experiments/day06/05_remote_openvla_smoke_test.py

The runner records:

- checkpoint identifier/path
- OpenVLA Git commit
- thesis project Git commit
- package versions
- GPU model
- GPU memory
- execution precision
- task suite
- task ID
- benchmark initial-state ID
- random seed
- center-crop setting
- requested and resolved unnormalization key
- model-image hash
- raw OpenVLA action
- final LIBERO action
- physical end-effector response
- task success

This provides provenance for every genuine learned-model smoke test.

---

## 12. Hardware Safety Gate

The runner uses conservative thesis-specific VRAM safeguards before
attempting real model loading.

These values are operational safeguards rather than universal OpenVLA
hardware requirements.

The local RTX 3050 was correctly rejected for BF16 inference.

No checkpoint was downloaded or loaded during local validation.

---

## 13. Remote Dependencies

The local environment currently reports:

flash-attn:
not installed

bitsandbytes:
not installed

The pinned BF16 OpenVLA loader requires FlashAttention because it uses:

attn_implementation = flash_attention_2

A remote BF16 environment must therefore contain a compatible
FlashAttention installation.

bitsandbytes is required only when 8-bit or 4-bit loading is explicitly
requested.

---

## 14. Preferred Baseline Precision

For the principal OpenVLA baseline, full BF16 inference is preferred on
a sufficiently capable remote GPU.

Quantized inference should not silently replace the principal baseline.

If quantized evaluation is later performed, its precision configuration
must be recorded and reported separately.

---

## 15. Scientific Boundary

No learned OpenVLA inference result has yet been produced.

The work completed on 21 September validates:

- exact source contract
- policy architecture
- preprocessing/inference interface
- action conversion
- evaluator compatibility
- remote execution safety
- experiment provenance

Actual learned OpenVLA task behavior remains a subsequent remote-GPU
experiment.

---

## 16. Next Learned-Model Step

On suitable remote compute:

checkpoint
->
get_vla(cfg)
->
get_processor(cfg)
->
OpenVLAPolicy
->
LIBERO observation
->
genuine OpenVLA action
->
physical simulator response
->
TrialRecord

The first objective will be a single genuine smoke-test action before
scaling to full rollouts and multi-state baseline evaluation.
