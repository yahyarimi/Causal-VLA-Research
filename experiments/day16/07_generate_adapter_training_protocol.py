"""
Day 16 Block 3 — Evidence-grounded adapter training protocol.

Scheduled research date: 2026-10-01
Actual catch-up preparation: 2026-10-02

Design and documentation only.
No model loading, inference, training, or simulation.
"""

import ast
import hashlib
import json
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

PROTOCOL = ROOT / (
    "notes/day16_block3_adapter_training_protocol.md"
)

MANIFEST = ROOT / (
    "outputs/day16/07_adapter_training_protocol_manifest.json"
)

SOURCES = [
    "src/reasoning/learned_state_adapter.py",
    "src/reasoning/fixed_probe_adapter.py",
    "experiments/day13/03_test_learned_reasoning_adapter.py",
    "experiments/day13/04_independent_adapter_audit.py",
    "experiments/day14/03_zero_adapter_real_integration.py",
    "experiments/day14/06_real_fixed_probe_inference.py",
    "outputs/day14/01_real_checkpoint_baseline.json",
    "outputs/day14/03_zero_adapter_real_integration.json",
    "outputs/day14/06_real_fixed_probe_inference.json",
    "outputs/day16/04_midterm_sections_manifest.json",
    "reports/midterm/2026-10-01_catchup_research_sections.md",
    "papers/paper1/integrated_preliminary_manuscript_2026-09-30.md",
    "outputs/day15/07_results_recomputed_metrics.json",
]


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(relative):
    return json.loads(
        (ROOT / relative).read_text(encoding="utf-8")
    )


def git(*args):
    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
    )


def write_once_or_identical(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists():
        require(
            path.read_text(encoding="utf-8") == content,
            "Existing generated artifact differs: " + str(path),
        )
        print("Existing output verified:", path.relative_to(ROOT))
    else:
        path.write_text(content, encoding="utf-8")
        print("Created:", path.relative_to(ROOT))


print("=" * 74)
print("DAY 16 BLOCK 3 — ADAPTER TRAINING PROTOCOL GENERATION")
print("=" * 74)

# -------------------------------------------------------
# 1. Check repository provenance and bootstrap files.
# -------------------------------------------------------

require(
    git("branch", "--show-current").decode().strip() == "main",
    "Expected branch main",
)

head = git("rev-parse", "--short", "HEAD").decode().strip()
remote = git("rev-parse", "--short", "origin/main").decode().strip()

require(
    head == "d11b139" and remote == head,
    "Expected synchronized Block 2 checkpoint d11b139",
)

status = {
    item.decode()
    for item in git(
        "status", "--porcelain=v1",
        "--untracked-files=all", "-z"
    ).split(b"\0")
    if item
}

allowed = {
    "?? experiments/day16/07_generate_adapter_training_protocol.py",
    "?? outputs/day16/07_adapter_training_protocol_generation.txt",
    "?? outputs/day16/07_adapter_training_protocol_initial_failure.txt",
    "?? outputs/day16/07_adapter_training_protocol_index_failure.txt",
    "?? outputs/day16/07_adapter_training_protocol_manifest.json",
    "?? notes/day16_block3_adapter_training_protocol.md",
}

require(
    status <= allowed,
    "Unexpected repository change: "
    + repr(sorted(status - allowed)),
)

# -------------------------------------------------------
# 2. Verify archived evidence before writing.
# -------------------------------------------------------

for relative, count in (
    ("outputs/day15/04_methodology_source_manifest.json", 17),
    ("outputs/day15/07_results_source_manifest.json", 12),
    ("outputs/day15/10_consolidation_manifest.json", 8),
    ("outputs/day16/04_midterm_sections_manifest.json", 6),
):
    record = read_json(relative)
    hashes = record["source_file_sha256"]

    require(len(hashes) == count, "Wrong source-manifest length")

    for name, expected in hashes.items():
        require(
            sha(ROOT / name) == expected,
            "Historical research fingerprint mismatch: " + name,
        )

    print(f"PASS: prior source fingerprints {count}/{count}")

for source in SOURCES:
    require(
        (ROOT / source).is_file(),
        "Missing required protocol source: " + source,
    )

# -------------------------------------------------------
# 3. Independently inspect implementation symbols.
# -------------------------------------------------------

adapter_path = ROOT / "src/reasoning/learned_state_adapter.py"
adapter_source = adapter_path.read_text(encoding="utf-8")
adapter_tree = ast.parse(adapter_source)

classes = {
    node.name
    for node in adapter_tree.body
    if isinstance(node, ast.ClassDef)
}

functions = {
    node.name
    for node in adapter_tree.body
    if isinstance(node, ast.FunctionDef)
}

require(
    "ReasoningStateAdapter" in classes,
    "Expected reasoning adapter class not present",
)

require(
    "inject_reasoning_at_state_projection" in functions,
    "Expected state-projection injection function missing",
)

probe_source = (
    ROOT / "src/reasoning/fixed_probe_adapter.py"
).read_text(encoding="utf-8")

probe_tree = ast.parse(probe_source)

probe_functions = {
    node.name
    for node in probe_tree.body
    if isinstance(node, ast.FunctionDef)
}

require(
    "make_fixed_probe_adapter" in probe_functions,
    "Fixed-probe construction function missing",
)

toy = (
    ROOT / "experiments/day13/03_test_learned_reasoning_adapter.py"
).read_text(encoding="utf-8")

require(
    "AdamW(" in toy
    and "mse_loss(" in toy
    and "requires_grad_(False)" in toy,
    "Expected Day 13 toy-training features missing",
)

# These checks identify existing source elements; they do
# not establish compatibility with the real training loss.

real = read_json(
    "outputs/day14/06_real_fixed_probe_inference.json"
)

zero = read_json(
    "outputs/day14/03_zero_adapter_real_integration.json"
)

baseline = read_json(
    "outputs/day14/01_real_checkpoint_baseline.json"
)

inference_records = (
    ("original_baseline", baseline, 2),
    ("zero_adapter", zero, 3),
    ("fixed_probe", real, 6),
)

for name, record, expected_count in inference_records:
    require(
        type(record.get("model_inferences")) is int
        and record["model_inferences"] == expected_count,
        "Unexpected inference count for " + name,
    )

    require(
        isinstance(record.get("records"), list)
        and len(record["records"]) == expected_count,
        "Inference/record count mismatch for " + name,
    )

    require(
        record.get("adapter_training_steps") == 0
        and record.get("simulator_actions") == 0,
        "Unexpected training or simulator execution in " + name,
    )

total_historical_inferences = sum(
    record["model_inferences"]
    for _, record, _ in inference_records
)

require(
    total_historical_inferences == 11,
    "Combined historical inference count mismatch",
)

print(
    "PASS: archived inference counts: "
    "baseline=2, zero_adapter=3, fixed_probe=6; total=11"
)

require(
    real["adapter_is_trained"] is False
    and real["adapter_training_steps"] == 0
    and real["simulator_actions"] == 0,
    "Incorrect real-checkpoint training status",
)

require(
    real["semantic_equivalence_independently_validated"]
    is False,
    "Incorrect synthetic-ID semantic validation status",
)

require(
    len(real["records"]) == 6,
    "Incorrect fixed-probe record count",
)

require(
    zero["zero_adapter_output_verified"] is True,
    "Archived zero-adapter result not verified",
)

# Check the tracked inventory without claiming that external
# datasets are absent.
tracked = [
    p.decode()
    for p in git("ls-files", "-z").split(b"\0")
    if p
]

keywords = (
    "reasoning_label",
    "reasoning_annotation",
    "trajectory_split",
    "training_split",
    "split_manifest",
    "dataset_manifest",
)

matching_paths = sorted(
    name for name in tracked
    if any(k in name.lower() for k in keywords)
)

# -------------------------------------------------------
# 4. Draft the protocol and explicit readiness gates.
# -------------------------------------------------------

document = """# Day 16 Block 3 — Reasoning-Conditioned VLA Training and Evaluation Protocol

**Scheduled research date:** October 1, 2026.

**Actual catch-up preparation date:** October 2, 2026.

**Starting checkpoint:** `d11b139`.

**Status:** Proposed experimental protocol, not an executed
training study.

## 1. Research objective and hypothesis

The thesis investigates whether independently meaningful,
structured reasoning information can improve the faithfulness
of a pretrained Vision–Language–Action policy's robotic
actions to its task instructions, visual observations, and
intended intermediate outcomes.

The primary research question is whether a learned
reasoning-conditioned adapter changes policy behavior in
semantically justified ways and improves evaluation outcomes
relative to appropriate controls.

The historical prompt experiment, Day 13 toy adapter tests,
Day 14 real-checkpoint tests, and future trained-adapter
experiments must remain distinct evidence categories.

The current evidence establishes technical feasibility of
conditioning-pathway integration. It does not demonstrate a
learned improvement in causal reasoning–action faithfulness.

## 2. Verified implementation starting point

The repository contains
`src/reasoning/learned_state_adapter.py`, including
`ReasoningStateAdapter` and
`inject_reasoning_at_state_projection`.

The repository also contains a fixed-probe construction
function in `src/reasoning/fixed_probe_adapter.py`.

The Day 13 implementation includes a toy frozen-backbone
training smoke test using AdamW and MSE loss. That verifies
an isolated optimization mechanism; it is not evidence
that the real SmolVLA action-generation training path
has been successfully differentiated through the adapter.

Day 14 demonstrated first-action preservation with a
zero adapter and sensitivity with a fixed, nonzero
untrained probe at the real pretrained checkpoint.

Across three archived real-checkpoint experiments,
the original baseline recorded two inferences,
zero-adapter integration recorded three, and the
fixed untrained probe recorded six: eleven in total.
These distinct experiments recorded zero adapter-training
steps and zero simulator actions.

## 3. Reasoning-state representation

Preserve exactly five structured fields:

`r_t = (q_t, e_t, rho_t, u_t, g_t)`.

The field names and their precise annotation definitions
must be reconciled against the thesis methodology and
approved by a reviewer before a training dataset is built.

**Gripper intention is represented within the existing
action-intention field `u_t`; it is not a sixth field.**

The fixed synthetic categorical IDs used during the
real-checkpoint probe are diagnostic inputs, not
semantically verified ground-truth labels.

Do not infer semantic correctness from the presence
of an embedding table, numerical action differences,
or the appearance of a learned representation.

## 4. Annotation schema and provenance

Each training example must link a task, trajectory,
time index, causal observation history, language
instruction, intended reasoning state, and the
corresponding expert action or action chunk.

The annotation record should include:

- Dataset identifier, task identifier, scene identifier,
  trajectory/episode identifier, and timestep.
- Observation and instruction provenance, including
  input checksums where practical.
- The five field values and a versioned label vocabulary.
- A written definition for each field and allowed values.
- Evidence supporting each label from information
  observable at the decision time.
- Annotation status, reviewer decisions, disagreements,
  exclusions, and annotation-version metadata.
- Explicit documentation that gripper intention is
  a part of `u_t`.

Annotations must not use future observations,
terminal success labels, or post-action consequences
as if they were available to the acting policy at time t.

A reviewer must check whether two labels represent
real semantic differences or only paraphrases.
Ambiguous or unsupported labels must be excluded
from supervised learning until resolved.

No annotation dataset is declared ready solely because
the repository contains experimental probe IDs.

## 5. Dataset preparation and leakage prevention

Create a manifest defining source episodes,
eligible tasks, annotation versions, and exact split
assignments before fitting a model.

Use **episode/trajectory-level separation** as the
minimum splitting unit. Ensure no overlapping action
windows, duplicate frames, or adjacent examples from
the same source episode are distributed across splits.

Separately define in-distribution held-out episodes
and held-out-task/generalization evaluations where
the available task distribution supports them.

If near-duplicate scenes, demonstrations, or task
templates create leakage, use stronger grouping.
Fit categorical vocabularies and any data-driven
normalization only from the training portion.

Freeze the test partition definition before training.
Select checkpoints and hyperparameters with training
and validation data only.

Record sample counts, trajectories, tasks, missing
fields, ambiguous labels, excluded examples, and
label distributions per split.

The currently inspected Git-tracked filename inventory
does not establish that a suitable labeled training
dataset or trajectory-level split manifest exists.

## 6. Model and frozen-backbone contract

Use the existing pretrained policy as the reference
baseline. Preserve an explicit unconditioned inference
path and a zero-adapter identity-control path.

Before real training, inspect the installed SmolVLA
source and identify the exact policy action-generation
loss, state-projection insertion point, tensor shapes,
device/dtype transitions, and batch schema.

The Day 13 toy MSE loss must **not** be assumed to
be the correct training objective for the real policy.

If the installed policy uses flow matching, training
must connect the conditioning adapter to its verified
native flow-matching loss, not replace that objective
with an unsupported action-vector surrogate.

Specify the trainable parameter allowlist and freeze
the remaining pretrained model parameters.

Before the first optimizer step, verify:

1. Only approved adapter parameters require gradients.
2. Gradients reach the adapter from the actual policy
   training loss.
3. The frozen pretrained parameters receive no updates.
4. The zero-initialized output preserves the baseline
   at initialization under the tested input conditions.
5. The initialization's first-step gradient behavior
   is understood, including whether upstream embeddings
   initially receive zero gradients.
6. Temporary injection hooks are not duplicated or
   retained after inference or training context exit.
7. Checkpoint save/reload restores both learned
   conditioning behavior and the reference policy.

Track checkpoint hashes and explicitly compare
pretraining backbone tensors before and after training.

## 7. Candidate optimization procedure

Only after all annotation and integration gates pass,
consider adapter-only optimization using the verified
native pretrained-policy training objective:

`L_train = L_native_action(policy, observations,
instruction, expert_actions; adapter(r_t))`.

The expression is a design placeholder. Its precise
implementation must be derived from the installed
policy API and validated through a gradient smoke test.

Do not add a causal-faithfulness regularizer without
a justified measurement target and an independent test
that the regularizer measures the intended property.

Determine batch size, learning rate, optimizer settings,
training duration, gradient accumulation, gradient
clipping, numerical precision, and checkpoint selection
from a reproducible pilot study, constrained by available
hardware. Do not treat untested values as validated.

Log loss components, learning rate, trainable-parameter
counts, device memory, gradients, numerical failures,
random seeds, and selected checkpoint provenance.

## 8. Baselines and negative controls

Predeclare separate conditions:

A. Original pretrained policy with no reasoning adapter.

B. Zero-initialized adapter with no training.

C. Trained adapter with reviewed, instruction-consistent
   reasoning labels.

D. Matched-capacity adapter control with reasoning
   information randomized or shuffled under a
   documented leakage-safe, task-aware procedure.

E. Controlled removal/ablation of one reasoning field,
   with the remaining input contract held constant.

F. Semantically reviewed prompt or lexical controls,
   where valid, maintained as a separate diagnostic
   rather than pooled with the adapter experiments.

Keep the task instruction and archived observation
identical within a paired comparison unless the
experiment explicitly studies their manipulation.

Avoid assuming that a same-token-count lexical
substitution preserves task meaning. The historical
'ready gripping' sensitivity is a warning against
that assumption.

## 9. Evaluation metrics and inference scope

Separate three levels of assessment.

**Technical integration:** Check restoration of the
unconditioned baseline, parameter freezing, hook
lifetime, action tensor validity, and determinism
under controlled noise and observation inputs.

**Offline reasoning–action analysis:** Report paired
action differences, intervention direction, per-field
effects, categorical uncertainty, and human-reviewed
semantic consistency. An increased L2 difference is
not by itself evidence of improved faithfulness.

Validate the semantics and sign conventions of
translation, rotation, and gripper commands before
interpreting the physical correctness of an action.

**Closed-loop robotic manipulation:** Use predefined
task-success criteria and report the numerator and
denominator for each task and condition, together
with failure classifications and relevant uncertainty.

Use complete episodes and comparable reset/noise
protocols for model comparisons. Do not combine
first-action diagnostics with short-horizon engineering
tests as if they were a single success benchmark.

For statistical inference, recognize the task and
episode as meaningful units. Repeated noise seeds
on the same archived state are not independent tasks.

Predeclare a primary evaluation endpoint before
running the held-out experiments. Report uncertainty
at a level appropriate to grouped and paired data.

## 10. Reproducibility and experiment registry

For each real training or evaluation run, record:

- Source commit, environment, dependency versions,
  pretrained checkpoint identity and content hash.
- Annotation dataset version, sample-selection
  procedure, grouping and frozen split manifests.
- Exact model modification, trainable parameter set,
  objective implementation, seed and optimizer.
- Validation-based checkpoint-selection rule.
- Baseline/control configuration and intervention
  semantics.
- Result manifests and independent negative tests.

Run experiment validation separately from the
training script. Preserve failed checks and report
failed or inconclusive experiments without suppressing
them.

## 11. Required readiness gates

**Gate G1 — Field semantics:** Definitions and
permitted values of all five fields approved,
including gripper intention within `u_t`.

**Gate G2 — Ground-truth annotations:** Reviewable,
provenance-linked, decision-time-valid annotations
available for actual eligible demonstrations.

**Gate G3 — Leakage-safe data:** Episode-grouped
training, validation, and test manifests independently
checked with duplicate and temporal-window tests.

**Gate G4 — Native training loss:** Actual installed
SmolVLA policy training loss and adapter gradient
path inspected and tested with a bounded smoke test.

**Gate G5 — Parameter isolation:** Backbone freezing,
adapter-only optimizer, gradient and checkpoint
restoration tests independently passed.

**Gate G6 — Controls and metrics:** Preregistered
baseline, shuffled-label/ablation controls, semantic
review rules, and evaluation metrics established.

**Gate G7 — Compute and safety:** Resource limits,
logging, deterministic seeds, recoverable checkpoints,
and simulator execution contract verified.

Do not start real adapter training while any required
gate is unverified.

## 12. Status and outstanding decisions

This document records a protocol-design step only.

The earlier toy training and fixed-probe feasibility
tests remain separate from actual supervised training
of the real pretrained policy.

No new adapter optimization, pretrained policy model
inference, simulator action, generalization finding,
or benchmark improvement is claimed here.

**Current training readiness:** Not yet established.
Data availability, annotation semantics, actual
SmolVLA training-loss integration, and independent
readiness tests must be resolved before execution.

The October 1 work is being completed as a catch-up
activity on October 2. No retrospective claim is
made that these checks or experiments were performed
on October 1.

## 13. Source evidence

- `src/reasoning/learned_state_adapter.py`
- `src/reasoning/fixed_probe_adapter.py`
- `experiments/day13/03_test_learned_reasoning_adapter.py`
- `experiments/day13/04_independent_adapter_audit.py`
- `experiments/day14/03_zero_adapter_real_integration.py`
- `experiments/day14/06_real_fixed_probe_inference.py`
- `outputs/day14/06_real_fixed_probe_inference.json`
- `reports/midterm/2026-10-01_catchup_research_sections.md`
- `papers/paper1/integrated_preliminary_manuscript_2026-09-30.md`
"""

# Verify each archived experiment against its actual
# Git-committed content. Do not depend on SOURCES indices.
for archived_record in (
    "outputs/day14/01_real_checkpoint_baseline.json",
    "outputs/day14/03_zero_adapter_real_integration.json",
    "outputs/day14/06_real_fixed_probe_inference.json",
):
    committed_bytes = git(
        "show", "HEAD:" + archived_record
    )

    committed_hash = hashlib.sha256(
        committed_bytes
    ).hexdigest()

    require(
        sha(ROOT / archived_record) == committed_hash,
        "Historical experiment differs from HEAD: "
        + archived_record,
    )

    print(
        "PASS: historical Git integrity:",
        archived_record,
    )

source_hashes = {
    name: sha(ROOT / name)
    for name in SOURCES
}

write_once_or_identical(PROTOCOL, document)

manifest = {
    "schema_version": "day16_block3_training_protocol_v1",
    "scheduled_research_date": "2026-10-01",
    "actual_preparation_date": "2026-10-02",
    "starting_commit": head,
    "protocol_path": str(PROTOCOL.relative_to(ROOT)),
    "protocol_sha256": sha(PROTOCOL),
    "source_file_sha256": source_hashes,
    "historical_real_inferences_by_experiment": {
        "original_baseline": baseline["model_inferences"],
        "zero_adapter": zero["model_inferences"],
        "fixed_probe": real["model_inferences"],
    },
    "historical_real_inferences_total":
        total_historical_inferences,
    "field_names": ["q", "e", "rho", "u", "g"],
    "gripper_intention_in_u": True,
    "verified_code_symbols": {
        "adapter_class": "ReasoningStateAdapter",
        "injection_function":
            "inject_reasoning_at_state_projection",
        "fixed_probe_factory": "make_fixed_probe_adapter",
    },
    "tracked_annotation_like_paths": matching_paths,
    "training_readiness_gates": {
        name: "unverified"
        for name in (
            "G1_field_semantics",
            "G2_ground_truth_annotations",
            "G3_leakage_safe_splits",
            "G4_native_training_loss",
            "G5_parameter_isolation",
            "G6_controls_and_metrics",
            "G7_compute_and_safety",
        )
    },
    "training_protocol_is_design_only": True,
    "actual_pretrained_policy_training_completed": False,
    "learned_faithfulness_improvement_demonstrated": False,
    "heldout_generalization_demonstrated": False,
    "benchmark_task_success_improvement_demonstrated": False,
    "additional_model_inferences": 0,
    "additional_adapter_training_steps": 0,
    "additional_simulator_actions": 0,
}

write_once_or_identical(
    MANIFEST,
    json.dumps(
        manifest,
        indent=2,
        ensure_ascii=False,
    ) + "\n",
)

require(
    sha(PROTOCOL) == manifest["protocol_sha256"],
    "Generated protocol fingerprint mismatch",
)

for name, expected in source_hashes.items():
    require(
        sha(ROOT / name) == expected,
        "Protocol source changed: " + name,
    )

print()
print("PASS: tracked adapter implementation symbols")
print("PASS: toy training correctly distinguished from real training")
print("PASS: real checkpoint remains untrained")
print("PASS: thirteen protocol-source fingerprints")
print("PASS: five-field representation; gripper within u")
print("PASS: seven readiness gates recorded as unverified")
print("PASS: no new inference, training, or simulation")
print("Tracked annotation-like paths:", len(matching_paths))
print("Protocol:", PROTOCOL.relative_to(ROOT))
print("Manifest:", MANIFEST.relative_to(ROOT))
print("DAY 16 BLOCK 3 PROTOCOL GENERATION: PASS")
