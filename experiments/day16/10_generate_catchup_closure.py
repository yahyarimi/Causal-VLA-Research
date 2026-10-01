"""
Day 16 Block 4 — Full-day evidence reconciliation.

Scheduled research date: 2026-10-01.
Actual catch-up preparation date: 2026-10-02.

Read-only evidence analysis and new report generation.
No model inference, adapter training, simulation,
or changes to the original UESTC Word form.
"""

import hashlib
import json
import math
import statistics
import subprocess
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

REPORT = ROOT / (
    "reports/midterm/"
    "2026-10-01_catchup_closure_evidence_review.md"
)

MANIFEST = ROOT / (
    "outputs/day16/10_catchup_closure_manifest.json"
)

SOURCES = (
    "outputs/day15/04_methodology_source_manifest.json",
    "outputs/day15/07_results_source_manifest.json",
    "outputs/day15/10_consolidation_manifest.json",
    "outputs/day12/03_multiseed_verified_aggregate.json",
    "outputs/day14/01_real_checkpoint_baseline.json",
    "outputs/day14/03_zero_adapter_real_integration.json",
    "outputs/day14/06_real_fixed_probe_inference.json",
    "outputs/day16/01_midterm_evidence_audit.json",
    "outputs/day16/02_midterm_evidence_verification.txt",
    "reports/midterm/2026-10-01_catchup_evidence_audit.md",
    "outputs/day16/04_midterm_sections_manifest.json",
    "outputs/day16/05_midterm_sections_verification.txt",
    "reports/midterm/2026-10-01_catchup_research_sections.md",
    "outputs/day16/07_adapter_training_protocol_manifest.json",
    "outputs/day16/08_adapter_training_protocol_verification.txt",
    "notes/day16_block3_adapter_training_protocol.md",
    "papers/paper1/integrated_preliminary_manuscript_2026-09-30.md",
    "outputs/day15/07_results_recomputed_metrics.json",
)

SEMANTIC = {
    "target_entity_swap",
    "spatial_relation_reversal",
    "action_intention_reversal",
    "gripper_intention_change",
    "expected_state_change",
}

SURFACE = {
    "surface_q_advance",
    "surface_u_advance_gripper_open",
    "surface_g_prepared_grasp",
    "surface_g_ready_gripping",
    "surface_g_grasp_ready",
}

CONTROLS_THREE = (
    "surface_g_prepared_grasp",
    "surface_g_ready_gripping",
    "surface_g_grasp_ready",
)

CONTROLS_TWO = (
    "surface_g_prepared_grasp",
    "surface_g_grasp_ready",
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def git(*arguments):
    return subprocess.check_output(
        ["git", *arguments],
        cwd=ROOT,
    )


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(relative):
    return json.loads(
        (ROOT / relative).read_text(encoding="utf-8")
    )


def mean(values):
    values = list(values)
    require(bool(values), "Empty measurement set")
    return statistics.fmean(values)


def close(left, right, label, tolerance=1e-9):
    require(
        math.isclose(
            float(left),
            float(right),
            rel_tol=0.0,
            abs_tol=tolerance,
        ),
        "Numerical disagreement: " + label,
    )


def distance(first, second):
    require(
        len(first) == len(second) == 7,
        "Expected seven action components",
    )
    return math.dist(
        [float(x) for x in first],
        [float(x) for x in second],
    )


def save_new_or_identical(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists():
        require(
            path.read_text(encoding="utf-8") == contents,
            "Previously generated output differs: " + str(path),
        )
        print("Existing output verified:", path.relative_to(ROOT))
    else:
        path.write_text(contents, encoding="utf-8")
        print("Created:", path.relative_to(ROOT))


print("=" * 76)
print("DAY 16 BLOCK 4 — FULL-DAY SCIENTIFIC RECONCILIATION")
print("=" * 76)

# ---------------------------------------------------------
# 1. Confirm the exact three committed Block checkpoints.
# ---------------------------------------------------------

require(
    git("branch", "--show-current").decode().strip()
    == "main",
    "Expected main branch",
)

require(
    git("rev-parse", "--short", "HEAD").decode().strip()
    == "c573e77",
    "Expected Block 3 checkpoint c573e77",
)

require(
    git("rev-parse", "--short", "origin/main").decode().strip()
    == "c573e77",
    "Remote-tracking main differs",
)

recent = git(
    "log", "-3", "--format=%h"
).decode().splitlines()

require(
    recent == ["c573e77", "d11b139", "73ccffa"],
    "Day 16 checkpoint sequence differs",
)

allowed_untracked = {
    "?? experiments/day16/10_generate_catchup_closure.py",
    "?? outputs/day16/10_catchup_closure_generation.txt",
    "?? outputs/day16/10_catchup_closure_manifest.json",
    "?? reports/midterm/"
    "2026-10-01_catchup_closure_evidence_review.md",
}

changes = {
    value.decode()
    for value in git(
        "status", "--porcelain=v1",
        "--untracked-files=all", "-z"
    ).split(b"\0")
    if value
}

require(
    changes <= allowed_untracked,
    "Unexpected repository changes: "
    + repr(sorted(changes - allowed_untracked)),
)

print("PASS: three consecutive committed research checkpoints")

# ---------------------------------------------------------
# 2. Revalidate immutable provenance chains.
# ---------------------------------------------------------

for name, count in (
    ("outputs/day15/04_methodology_source_manifest.json", 17),
    ("outputs/day15/07_results_source_manifest.json", 12),
    ("outputs/day15/10_consolidation_manifest.json", 8),
    ("outputs/day16/04_midterm_sections_manifest.json", 6),
    ("outputs/day16/07_adapter_training_protocol_manifest.json", 13),
):
    manifest = load(name)
    fingerprints = manifest["source_file_sha256"]

    require(
        len(fingerprints) == count,
        "Unexpected source-manifest size: " + name,
    )

    for relative, fingerprint in fingerprints.items():
        require(
            sha(ROOT / relative) == fingerprint,
            "Research source changed: " + relative,
        )

    print(f"PASS: historical provenance {count}/{count}")

block1 = load("outputs/day16/01_midterm_evidence_audit.json")
block2 = load("outputs/day16/04_midterm_sections_manifest.json")
block3 = load("outputs/day16/07_adapter_training_protocol_manifest.json")

for relative, fingerprint in block1[
    "source_file_sha256"
].items():
    require(
        sha(ROOT / relative) == fingerprint,
        "Block 1 provenance changed: " + relative,
    )

require(
    block1["scheduled_research_date"] == "2026-10-01"
    and block1["catchup_preparation_date"] == "2026-10-02",
    "Block 1 chronology mismatch",
)

require(
    block2["scheduled_date"] == "2026-10-01"
    and block2["actual_drafting_date"] == "2026-10-02",
    "Block 2 chronology mismatch",
)

require(
    block3["scheduled_research_date"] == "2026-10-01"
    and block3["actual_preparation_date"] == "2026-10-02",
    "Block 3 chronology mismatch",
)

print("PASS: evidence provenance and actual catch-up chronology")

# ---------------------------------------------------------
# 3. Recompute Day 12 historical intervention metrics.
# ---------------------------------------------------------

archive = load(
    "outputs/day12/03_multiseed_verified_aggregate.json"
)

rows = archive["comparison_rows"]

require(len(rows) == 165, "Historical row count mismatch")

groups = defaultdict(dict)
semantic_values = []
surface_values = []

for row in rows:
    group = (
        int(row["seed"]),
        int(row["state_id"]),
    )
    condition = row["condition_id"]

    require(
        condition not in groups[group],
        "Duplicate historical condition",
    )

    vector = [
        float(x) for x in row["action_difference"]
    ]

    require(
        len(vector) == 7
        and all(math.isfinite(x) for x in vector),
        "Invalid historical action vector",
    )

    full_l2 = math.sqrt(sum(x * x for x in vector))
    translation_l2 = math.sqrt(
        sum(x * x for x in vector[:3])
    )

    close(full_l2, row["action_l2"], "action L2")
    close(
        translation_l2,
        row["translation_l2"],
        "translation L2",
    )

    groups[group][condition] = {
        "action": full_l2,
        "translation": translation_l2,
    }

    if condition in SEMANTIC:
        semantic_values.append(full_l2)
    elif condition in SURFACE:
        surface_values.append(full_l2)
    else:
        require(
            condition == "subtask_paraphrase_control",
            "Unknown intervention condition",
        )

require(
    len(groups) == 15,
    "Expected 15 historical state/seed groups",
)

require(
    len({key[0] for key in groups}) == 3
    and len({key[1] for key in groups}) == 5,
    "Incorrect state or noise-seed coverage",
)

require(
    len(semantic_values) == 75
    and len(surface_values) == 75,
    "Incorrect intervention category counts",
)

expected_conditions = (
    SEMANTIC | SURFACE | {"subtask_paraphrase_control"}
)

three_contrasts = []
two_contrasts = []

for records in groups.values():
    require(
        set(records) == expected_conditions,
        "Incomplete paired intervention group",
    )

    changed = records[
        "expected_state_change"
    ]["translation"]

    three_contrasts.append(
        changed - mean(
            records[name]["translation"]
            for name in CONTROLS_THREE
        )
    )

    two_contrasts.append(
        changed - mean(
            records[name]["translation"]
            for name in CONTROLS_TWO
        )
    )

metrics = {
    "semantic_mean_action_l2": mean(semantic_values),
    "surface_mean_action_l2": mean(surface_values),
    "three_control_mean_translation_contrast":
        mean(three_contrasts),
    "two_control_mean_translation_contrast":
        mean(two_contrasts),
    "three_control_positive_groups":
        sum(x > 0 for x in three_contrasts),
    "two_control_positive_groups":
        sum(x > 0 for x in two_contrasts),
}

for key, reference in (
    ("semantic_mean_action_l2", "historical_semantic_mean"),
    ("surface_mean_action_l2", "historical_surface_mean"),
    ("three_control_mean_translation_contrast",
        "three_control_contrast"),
    ("two_control_mean_translation_contrast",
        "filtered_two_control_contrast"),
):
    close(
        metrics[key],
        block1[reference],
        "Block 1 reference: " + key,
    )

require(
    metrics["three_control_positive_groups"] == 0
    and metrics["two_control_positive_groups"] == 14,
    "Control sensitivity sign counts differ",
)

print("PASS: 165 action records; 15 complete paired groups")
print("PASS: independently recomputed control contrasts")

# ---------------------------------------------------------
# 4. Independently reconcile checkpoint experiments.
# ---------------------------------------------------------

experiment_paths = {
    "original_baseline":
        "outputs/day14/01_real_checkpoint_baseline.json",
    "zero_adapter":
        "outputs/day14/03_zero_adapter_real_integration.json",
    "fixed_probe":
        "outputs/day14/06_real_fixed_probe_inference.json",
}

expected_counts = {
    "original_baseline": 2,
    "zero_adapter": 3,
    "fixed_probe": 6,
}

for name, relative in experiment_paths.items():
    record = load(relative)

    require(
        record["model_inferences"] == expected_counts[name],
        "Incorrect archived experiment count: " + name,
    )

    require(
        len(record["records"]) == expected_counts[name],
        "Stored inference conditions do not match count",
    )

    require(
        record["adapter_training_steps"] == 0
        and record["simulator_actions"] == 0,
        "Unexpected archived training or simulator activity",
    )

    require(
        sha(ROOT / relative)
        == hashlib.sha256(
            git("show", "HEAD:" + relative)
        ).hexdigest(),
        "Archived experiment differs from committed evidence",
    )

require(
    block3["historical_real_inferences_by_experiment"]
    == expected_counts,
    "Block 3 reported inference breakdown differs",
)

require(
    block3["historical_real_inferences_total"] == 11,
    "Incorrect cumulative inference count",
)

probe = load(experiment_paths["fixed_probe"])
a, z, p, q, repeat, restored = probe["records"]

checkpoint_metrics = {
    "normalized_probe_activation_l2":
        distance(
            p["normalized_first_action"],
            a["normalized_first_action"],
        ),
    "normalized_reasoning_id_change_l2":
        distance(
            q["normalized_first_action"],
            p["normalized_first_action"],
        ),
    "postprocessed_probe_activation_l2":
        distance(
            p["postprocessed_first_action"],
            a["postprocessed_first_action"],
        ),
    "postprocessed_reasoning_id_change_l2":
        distance(
            q["postprocessed_first_action"],
            p["postprocessed_first_action"],
        ),
}

for name, value in checkpoint_metrics.items():
    close(
        value,
        block1["real_checkpoint_measurements"][name],
        "Real checkpoint " + name,
        tolerance=1e-12,
    )

for field in (
    "normalized_first_action",
    "postprocessed_first_action",
):
    close(
        distance(a[field], z[field]),
        0.0,
        "zero-adapter identity",
        tolerance=1e-12,
    )
    close(
        distance(a[field], restored[field]),
        0.0,
        "restored-baseline identity",
        tolerance=1e-12,
    )
    close(
        distance(p[field], repeat[field]),
        0.0,
        "probe repeatability",
        tolerance=1e-12,
    )

print("PASS: 2 + 3 + 6 = 11 distinct historical inferences")
print("PASS: all four fixed-probe action measurements")
print("PASS: zero-adapter identity and restoration")

# ---------------------------------------------------------
# 5. Reconcile scientific and administrative boundaries.
# ---------------------------------------------------------

verification_logs = (
    (
        "outputs/day16/02_midterm_evidence_verification.txt",
        "DAY 16 BLOCK 1 INDEPENDENT VERIFICATION: PASS",
        "Independent negative tests: 21/21 PASS",
    ),
    (
        "outputs/day16/05_midterm_sections_verification.txt",
        "DAY 16 BLOCK 2 INDEPENDENT VERIFICATION: PASS",
        "Deliberate negative tests: 20/20 PASS",
    ),
    (
        "outputs/day16/08_adapter_training_protocol_verification.txt",
        "DAY 16 BLOCK 3 INDEPENDENT VERIFICATION: PASS",
        "Independent negative tests: 29/29 PASS",
    ),
)

for name, marker, negative_marker in verification_logs:
    contents = (ROOT / name).read_text(encoding="utf-8")

    require(
        marker in contents
        and negative_marker in contents,
        "Earlier independent review incomplete: " + name,
    )

for key in (
    "trained_adapter_demonstrated",
    "trained_adapter_improvement_demonstrated",
    "heldout_generalization_demonstrated",
    "full_benchmark_success_demonstrated",
    "review_completed_by_this_audit",
    "official_form_submitted_by_this_audit",
):
    require(
        block1[key] is False,
        "Incorrect Block 1 scientific boundary: " + key,
    )

for key in (
    "qualifying_publication_entry_confirmed",
    "official_review_completed",
    "official_submission_completed",
):
    require(
        block2[key] is False,
        "Incorrect Block 2 administrative boundary: " + key,
    )

for key in (
    "actual_pretrained_policy_training_completed",
    "learned_faithfulness_improvement_demonstrated",
    "heldout_generalization_demonstrated",
    "benchmark_task_success_improvement_demonstrated",
):
    require(
        block3[key] is False,
        "Incorrect Block 3 scientific boundary: " + key,
    )

require(
    block3["field_names"] == ["q", "e", "rho", "u", "g"]
    and block3["gripper_intention_in_u"] is True,
    "Reasoning-state schema differs",
)

gates = block3["training_readiness_gates"]

require(
    len(gates) == 7
    and all(value == "unverified" for value in gates.values()),
    "Training readiness claimed without evidence",
)

activity = (
    (block1, "additional_model_inferences",
     "additional_training_steps", "additional_simulator_actions"),
    (block2, "additional_model_inferences",
     "additional_training_steps", "additional_simulator_actions"),
    (block3, "additional_model_inferences",
     "additional_adapter_training_steps", "additional_simulator_actions"),
)

for item in activity:
    record, *names = item
    for name in names:
        require(
            type(record[name]) is int and record[name] == 0,
            "Unverified new experimental activity: " + name,
        )

print("PASS: 21 + 20 + 29 = 70 independent negative tests")
print("PASS: seven readiness gates remain unverified")
print("PASS: no unsupported training or publication claims")

# ---------------------------------------------------------
# 6. Protect original university form.
# ---------------------------------------------------------

form_name = block2["original_form_path"]
form_path = ROOT / form_name
form_hash = sha(form_path)

require(
    form_hash == block1["form_sha256"]
    == block2["original_form_sha256"],
    "University Word form differs between checkpoints",
)

require(
    subprocess.run(
        ["git", "check-ignore", "-q", "--", form_name],
        cwd=ROOT,
    ).returncode == 0,
    "University Word form is not excluded",
)

require(
    form_name.encode() not in git("ls-files", "-z").split(b"\0"),
    "Original Word form has been tracked",
)

print("PASS: original UESTC Word form preserved")

# ---------------------------------------------------------
# 7. Generate a reviewable closure document.
# ---------------------------------------------------------

report = f"""# October 1 Research Catch-up — Day 16 Closure Evidence Review

**Scheduled research date:** October 1, 2026.

**Actual catch-up preparation date:** October 2, 2026.

**Status:** Block 4 evidence-review draft, pending independent
verification, documentation, and Git checkpoint.

## 1. Completed research checkpoints

- Block 1, midterm evidence audit: `73ccffa`.
- Block 2, UESTC research narrative: `d11b139`.
- Block 3, adapter training/evaluation protocol: `c573e77`.

All three commits were verified as consecutive and present
on the synchronized local and remote-tracking main branch.

## 2. Consolidated historical first-action evidence

The archived intervention records contain 165 comparisons
from five states, three sampling-noise seeds, and eleven
conditions per paired state/seed group.

There are 15 paired groups; the 165 records are not
165 independent robotic trajectories or tasks.

The independently recomputed mean first-action L2
difference for semantic conditions is
{metrics["semantic_mean_action_l2"]:.10f}.

The corresponding surface-control mean is
{metrics["surface_mean_action_l2"]:.10f}.

For the expected-state translation comparison, the
contrast against three lexical controls is
{metrics["three_control_mean_translation_contrast"]:+.10f},
with {metrics["three_control_positive_groups"]}/15 positive groups.

When the potentially meaning-changing 'ready gripping'
control is excluded, the contrast becomes
{metrics["two_control_mean_translation_contrast"]:+.10f},
with {metrics["two_control_positive_groups"]}/15 positive groups.

The reversal emphasizes sensitivity to control semantics.
It does not establish a general improvement in causal
reasoning–action faithfulness.

## 3. Distinct pretrained-checkpoint experiments

The archived real-checkpoint experiments comprise:

- Two original-baseline first-action inferences.
- Three zero-adapter integration inferences.
- Six untrained fixed-probe inferences.

This is eleven recorded historical inferences across
three distinct experiments, not eleven inferences
within the fixed-probe experiment alone.

Zero-adapter baseline preservation, restoration, and
fixed-probe repeatability were independently reconciled.

The normalized fixed-probe activation difference was
{checkpoint_metrics["normalized_probe_activation_l2"]:.12f}.

The normalized synthetic reasoning-ID change difference was
{checkpoint_metrics["normalized_reasoning_id_change_l2"]:.12f}.

These experiments used an untrained fixed probe.
The categorical input meanings remain unvalidated.

## 4. Midterm research materials

The existing UESTC student working documents are:

- `reports/midterm/2026-10-01_catchup_evidence_audit.md`
- `reports/midterm/2026-10-01_catchup_research_sections.md`

The original university Word form remains unchanged
and excluded from ordinary Git staging.

No qualifying publication entry, completed supervisor
review, committee evaluation, signed approval, or official
university submission has been established by these audits.

## 5. Adapter training protocol

The verified training protocol is:

`notes/day16_block3_adapter_training_protocol.md`

It preserves the five reasoning fields
`(q, e, rho, u, g)`, with gripper intention within `u`.

Seven training-readiness gates remain unverified.
In particular, a semantically reviewed annotation dataset,
leakage-safe demonstration splits, and gradient integration
with the real policy's native training objective have not
yet been established.

The historical toy optimization and real frozen-probe
tests do not constitute completed real-policy adapter training.

## 6. Cross-block independent verification

- Block 1: 21/21 negative tests passed.
- Block 2: 20/20 negative tests passed.
- Block 3: 29/29 negative tests passed.

These are 70 research-integrity negative tests across
three prior blocks; they are not 70 robot trials.

All applicable historical source manifests and
the Block 1–3 provenance records were rechecked.

## 7. Next research execution priorities

First, obtain reviewable definitions and annotation
guidelines for all five reasoning fields.

Second, establish and inspect suitable labeled
demonstrations and trajectory-grouped data splits.

Third, inspect the installed SmolVLA training loss,
prove gradient connectivity to the adapter, and
verify backbone freezing with a bounded smoke test.

Fourth, predeclare the relevant baseline, ablation,
shuffled-label and semantic consistency controls.

Only after the relevant readiness gates pass should
real pretrained-policy adapter training begin.

Held-out and closed-loop manipulation evaluations
must be reported separately from first-action diagnostics.

## 8. Status and remaining approval boundaries

No new pretrained inference, adapter training, or
simulator execution occurred during this review.

No new evidence of improved learned causal faithfulness,
held-out generalization, or benchmark task success
was generated.

The report records actual catch-up preparation
on October 2 rather than claiming research execution
on October 1.

**Block 4 status:** Prepared for independent verification;
the final documentation and Git checkpoint remain pending.
"""

source_hashes = {
    relative: sha(ROOT / relative)
    for relative in SOURCES
}

save_new_or_identical(REPORT, report)

closure_manifest = {
    "schema_version": "day16_block4_closure_review_v1",
    "scheduled_research_date": "2026-10-01",
    "actual_preparation_date": "2026-10-02",
    "starting_commit": "c573e77",
    "completed_block_commits": {
        "block1": "73ccffa",
        "block2": "d11b139",
        "block3": "c573e77",
    },
    "block4_status": "prepared_pending_independent_verification",
    "report_path": str(REPORT.relative_to(ROOT)),
    "report_sha256": sha(REPORT),
    "source_file_sha256": source_hashes,
    "original_form_path": form_name,
    "original_form_sha256": form_hash,
    "historical_comparison_rows": len(rows),
    "historical_paired_groups": len(groups),
    "historical_state_count": 5,
    "historical_noise_seed_count": 3,
    "historical_conditions_per_group": 11,
    "recomputed_historical_metrics": metrics,
    "real_checkpoint_inferences_by_experiment": expected_counts,
    "real_checkpoint_inferences_total": 11,
    "recomputed_checkpoint_metrics": checkpoint_metrics,
    "prior_negative_tests_by_block": {
        "block1": 21,
        "block2": 20,
        "block3": 29,
    },
    "reasoning_fields": ["q", "e", "rho", "u", "g"],
    "gripper_intention_in_u": True,
    "training_readiness_gates": gates,
    "supervisor_review_confirmed": False,
    "official_midterm_submission_confirmed": False,
    "qualifying_publication_confirmed": False,
    "real_adapter_training_completed": False,
    "learned_faithfulness_improvement_demonstrated": False,
    "heldout_generalization_demonstrated": False,
    "benchmark_task_success_improvement_demonstrated": False,
    "additional_model_inferences": 0,
    "additional_adapter_training_steps": 0,
    "additional_simulator_actions": 0,
}

save_new_or_identical(
    MANIFEST,
    json.dumps(
        closure_manifest,
        indent=2,
        ensure_ascii=False,
    ) + "\n",
)

require(
    sha(REPORT) == closure_manifest["report_sha256"],
    "Closure report fingerprint mismatch",
)

require(
    sha(form_path) == form_hash,
    "Original university form changed",
)

for relative, expected in source_hashes.items():
    require(
        sha(ROOT / relative) == expected,
        "Closure source changed: " + relative,
    )

print()
print("PASS: 18/18 closure evidence-source fingerprints")
print("PASS: 165 historical comparisons / 15 paired groups")
print("PASS: independent action and checkpoint reconciliation")
print("PASS: Day 14 experiment counts 2 + 3 + 6 = 11")
print("PASS: prior negative tests 21 + 20 + 29 = 70")
print("PASS: seven training-readiness gates unverified")
print("PASS: original university Word form preserved")
print("PASS: correct catch-up chronology")
print("PASS: no new inference, training, or simulation")
print("Closure report:", REPORT.relative_to(ROOT))
print("Closure manifest:", MANIFEST.relative_to(ROOT))
print("DAY 16 BLOCK 4 CLOSURE GENERATION: PASS")
