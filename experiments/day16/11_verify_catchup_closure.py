"""
Day 16 Block 4: independent full-day closure verification.

Scheduled: 2026-10-01
Actual catch-up: 2026-10-02

Independently reconstruct historical numerical results,
check source provenance, and reject deliberate corruption.

No model inference, training, simulator use, or form edits.
"""

import copy
import hashlib
import json
import math
import re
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

EXPECTED_SOURCES = {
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
}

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

THREE_CONTROLS = (
    "surface_g_prepared_grasp",
    "surface_g_ready_gripping",
    "surface_g_grasp_ready",
)

TWO_CONTROLS = (
    "surface_g_prepared_grasp",
    "surface_g_grasp_ready",
)

EXPECTED_COUNTS = {
    "original_baseline": 2,
    "zero_adapter": 3,
    "fixed_probe": 6,
}

EXPECTED_COMMITS = {
    "block1": "73ccffa",
    "block2": "d11b139",
    "block3": "c573e77",
}

EXPECTED_GATES = {
    "G1_field_semantics",
    "G2_ground_truth_annotations",
    "G3_leakage_safe_splits",
    "G4_native_training_loss",
    "G5_parameter_isolation",
    "G6_controls_and_metrics",
    "G7_compute_and_safety",
}

HEADINGS = tuple(
    f"## {number}. {name}"
    for number, name in (
        (1, "Completed research checkpoints"),
        (2, "Consolidated historical first-action evidence"),
        (3, "Distinct pretrained-checkpoint experiments"),
        (4, "Midterm research materials"),
        (5, "Adapter training protocol"),
        (6, "Cross-block independent verification"),
        (7, "Next research execution priorities"),
        (8, "Status and remaining approval boundaries"),
    )
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def git(*args):
    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
    )


def sha_bytes(content):
    return hashlib.sha256(content).hexdigest()


def sha_file(path):
    return sha_bytes(path.read_bytes())


def sha_text(content):
    return sha_bytes(content.encode("utf-8"))


def load(relative):
    return json.loads(
        (ROOT / relative).read_text(encoding="utf-8")
    )


def mean(values):
    values = list(values)
    require(len(values) > 0, "Empty measurement population")
    return statistics.fmean(values)


def close(left, right, label, atol=1e-9):
    require(
        math.isclose(
            float(left),
            float(right),
            abs_tol=atol,
            rel_tol=0.0,
        ),
        "Numerical disagreement: " + label,
    )


def normalized(content):
    return " ".join(content.split())


def action_l2(first, second):
    require(
        len(first) == len(second) == 7,
        "Invalid seven-component action vector",
    )
    return math.dist(
        [float(x) for x in first],
        [float(x) for x in second],
    )


print("=" * 76)
print("DAY 16 BLOCK 4 — INDEPENDENT CLOSURE VERIFICATION")
print("=" * 76)

# ------------------------------------------------------
# 1. Independent repository and source checks.
# ------------------------------------------------------

require(
    git("branch", "--show-current").decode().strip()
    == "main",
    "Unexpected Git branch",
)

require(
    git("rev-parse", "--short", "HEAD").decode().strip()
    == "c573e77",
    "Incorrect Block 3 starting commit",
)

require(
    git("rev-parse", "--short", "origin/main").decode().strip()
    == "c573e77",
    "Remote-tracking commit differs",
)

require(
    git("log", "-3", "--format=%h").decode().splitlines()
    == ["c573e77", "d11b139", "73ccffa"],
    "Unexpected Block 1–3 checkpoint order",
)

require(
    subprocess.run(
        ["git", "diff", "--quiet"],
        cwd=ROOT,
    ).returncode == 0,
    "Unexpected tracked-file changes",
)

require(
    subprocess.run(
        ["git", "diff", "--cached", "--quiet"],
        cwd=ROOT,
    ).returncode == 0,
    "Unexpected staged files",
)

for name, count in (
    ("outputs/day15/04_methodology_source_manifest.json", 17),
    ("outputs/day15/07_results_source_manifest.json", 12),
    ("outputs/day15/10_consolidation_manifest.json", 8),
    ("outputs/day16/04_midterm_sections_manifest.json", 6),
    ("outputs/day16/07_adapter_training_protocol_manifest.json", 13),
):
    source_manifest = load(name)
    fingerprints = source_manifest["source_file_sha256"]

    require(
        len(fingerprints) == count,
        "Historical source count mismatch: " + name,
    )

    for relative, fingerprint in fingerprints.items():
        require(
            sha_file(ROOT / relative) == fingerprint,
            "Historical evidence changed: " + relative,
        )

    print(f"PASS: historical source manifest {count}/{count}")

# ------------------------------------------------------
# 2. Recompute Day 12 metrics from archived vectors.
# ------------------------------------------------------

archive = load(
    "outputs/day12/03_multiseed_verified_aggregate.json"
)

rows = archive["comparison_rows"]

require(
    len(rows) == 165,
    "Unexpected archived comparison population",
)

groups = defaultdict(dict)
semantic_values = []
surface_values = []
paraphrase_count = 0

for row in rows:

    group = (
        int(row["seed"]),
        int(row["state_id"]),
    )

    condition = row["condition_id"]

    require(
        group[1] in range(5),
        "Unexpected archived state",
    )

    require(
        condition not in groups[group],
        "Repeated condition in paired group",
    )

    difference = [
        float(x)
        for x in row["action_difference"]
    ]

    require(
        len(difference) == 7
        and all(math.isfinite(x) for x in difference),
        "Nonfinite or incorrectly shaped action vector",
    )

    full = math.sqrt(sum(x * x for x in difference))
    translation = math.sqrt(
        sum(x * x for x in difference[:3])
    )

    close(full, row["action_l2"], "Archived action L2")
    close(
        translation,
        row["translation_l2"],
        "Archived translation L2",
    )

    groups[group][condition] = {
        "action": full,
        "translation": translation,
    }

    if condition in SEMANTIC:
        semantic_values.append(full)

    elif condition in SURFACE:
        surface_values.append(full)

    else:
        require(
            condition == "subtask_paraphrase_control",
            "Unrecognized historical condition",
        )
        paraphrase_count += 1

require(
    len(groups) == 15,
    "Incorrect independent paired-group count",
)

require(
    len({seed for seed, _ in groups}) == 3,
    "Incorrect sampling-noise seed count",
)

require(
    len({state for _, state in groups}) == 5,
    "Incorrect archived state count",
)

require(
    len(semantic_values) == 75
    and len(surface_values) == 75
    and paraphrase_count == 15,
    "Intervention-category denominators differ",
)

expected_conditions = (
    SEMANTIC | SURFACE | {"subtask_paraphrase_control"}
)

three = []
two = []

for conditions in groups.values():

    require(
        set(conditions) == expected_conditions,
        "Missing or duplicated paired intervention condition",
    )

    target = conditions[
        "expected_state_change"
    ]["translation"]

    three.append(
        target - mean(
            conditions[name]["translation"]
            for name in THREE_CONTROLS
        )
    )

    two.append(
        target - mean(
            conditions[name]["translation"]
            for name in TWO_CONTROLS
        )
    )

computed_metrics = {
    "semantic_mean_action_l2": mean(semantic_values),
    "surface_mean_action_l2": mean(surface_values),
    "three_control_mean_translation_contrast": mean(three),
    "two_control_mean_translation_contrast": mean(two),
    "three_control_positive_groups": sum(x > 0 for x in three),
    "two_control_positive_groups": sum(x > 0 for x in two),
}

require(
    computed_metrics["three_control_positive_groups"] == 0,
    "Three-control positive-group count mismatch",
)

require(
    computed_metrics["two_control_positive_groups"] == 14,
    "Two-control positive-group count mismatch",
)

block1 = load(
    "outputs/day16/01_midterm_evidence_audit.json"
)

for derived, original in (
    ("semantic_mean_action_l2", "historical_semantic_mean"),
    ("surface_mean_action_l2", "historical_surface_mean"),
    ("three_control_mean_translation_contrast",
     "three_control_contrast"),
    ("two_control_mean_translation_contrast",
     "filtered_two_control_contrast"),
):
    close(
        computed_metrics[derived],
        block1[original],
        "Prior evidence agreement: " + derived,
    )

print("PASS: independently recomputed 165 comparison records")
print("PASS: 15 complete paired groups and control contrasts")

# ------------------------------------------------------
# 3. Independently reconstruct Day 14 results.
# ------------------------------------------------------

experiment_paths = {
    "original_baseline":
        "outputs/day14/01_real_checkpoint_baseline.json",
    "zero_adapter":
        "outputs/day14/03_zero_adapter_real_integration.json",
    "fixed_probe":
        "outputs/day14/06_real_fixed_probe_inference.json",
}

for label, relative in experiment_paths.items():

    record = load(relative)

    require(
        type(record["model_inferences"]) is int
        and record["model_inferences"]
        == EXPECTED_COUNTS[label],
        "Incorrect inference population: " + label,
    )

    require(
        len(record["records"]) == EXPECTED_COUNTS[label],
        "Archived inference record count mismatch",
    )

    require(
        record["adapter_training_steps"] == 0
        and record["simulator_actions"] == 0,
        "Unexpected historical training or simulator activity",
    )

    require(
        sha_file(ROOT / relative)
        == sha_bytes(git("show", "HEAD:" + relative)),
        "Historical experiment differs from HEAD",
    )

probe = load(experiment_paths["fixed_probe"])

baseline, zero, probe_a, probe_b, repeat, restored = (
    probe["records"]
)

expected_ids = (
    "A_unmodified",
    "Z_zero_adapter",
    "P_fixed_probe_A",
    "Q_fixed_probe_B",
    "R_fixed_probe_A_repeat",
    "C_restored_unmodified",
)

require(
    tuple(
        record["condition_id"]
        for record in probe["records"]
    ) == expected_ids,
    "Unexpected fixed-probe condition ordering",
)

computed_checkpoint = {
    "normalized_probe_activation_l2": action_l2(
        probe_a["normalized_first_action"],
        baseline["normalized_first_action"],
    ),
    "normalized_reasoning_id_change_l2": action_l2(
        probe_b["normalized_first_action"],
        probe_a["normalized_first_action"],
    ),
    "postprocessed_probe_activation_l2": action_l2(
        probe_a["postprocessed_first_action"],
        baseline["postprocessed_first_action"],
    ),
    "postprocessed_reasoning_id_change_l2": action_l2(
        probe_b["postprocessed_first_action"],
        probe_a["postprocessed_first_action"],
    ),
}

for field in (
    "normalized_first_action",
    "postprocessed_first_action",
):

    for candidate in (zero, restored):
        close(
            action_l2(
                candidate[field],
                baseline[field],
            ),
            0.0,
            "Zero-adapter or restoration identity",
            atol=1e-12,
        )

    close(
        action_l2(
            probe_a[field],
            repeat[field],
        ),
        0.0,
        "Fixed-probe repeatability",
        atol=1e-12,
    )

for name, computed in computed_checkpoint.items():
    close(
        computed,
        block1["real_checkpoint_measurements"][name],
        "Independent real-checkpoint measurement: " + name,
        atol=1e-12,
    )

print("PASS: historical checkpoint counts 2 + 3 + 6 = 11")
print("PASS: four independently computed probe measurements")
print("PASS: baseline preservation and probe repeatability")

# ------------------------------------------------------
# 4. Independently inspect research-administration state.
# ------------------------------------------------------

block2 = load(
    "outputs/day16/04_midterm_sections_manifest.json"
)

block3 = load(
    "outputs/day16/07_adapter_training_protocol_manifest.json"
)

require(
    block2["original_form_path"]
    == "reports/midterm/Midterm_Report_Draft.docx",
    "Unexpected original university form path",
)

original_form = ROOT / block2["original_form_path"]

require(
    original_form.is_file()
    and sha_file(original_form)
    == block1["form_sha256"]
    == block2["original_form_sha256"],
    "Original university form fingerprint changed",
)

require(
    subprocess.run(
        [
            "git", "check-ignore", "-q", "--",
            block2["original_form_path"],
        ],
        cwd=ROOT,
    ).returncode == 0,
    "Original university form no longer ignored",
)

require(
    block2["original_form_path"].encode()
    not in git("ls-files", "-z").split(b"\0"),
    "Original university form is unexpectedly tracked",
)

require(
    block3["field_names"] == ["q", "e", "rho", "u", "g"]
    and block3["gripper_intention_in_u"] is True,
    "Reasoning schema changed",
)

require(
    set(block3["training_readiness_gates"])
    == EXPECTED_GATES,
    "Training-readiness gate schema changed",
)

require(
    all(
        value == "unverified"
        for value
        in block3["training_readiness_gates"].values()
    ),
    "Unverified training readiness was promoted",
)

require(
    block3["historical_real_inferences_by_experiment"]
    == EXPECTED_COUNTS,
    "Block 3 historical inference counts differ",
)

require(
    block3["historical_real_inferences_total"] == 11,
    "Block 3 inference total differs",
)

# Check independently recorded reviews.
negative_log_markers = (
    (
        "outputs/day16/02_midterm_evidence_verification.txt",
        "Independent negative tests: 21/21 PASS",
    ),
    (
        "outputs/day16/05_midterm_sections_verification.txt",
        "Deliberate negative tests: 20/20 PASS",
    ),
    (
        "outputs/day16/08_adapter_training_protocol_verification.txt",
        "Independent negative tests: 29/29 PASS",
    ),
)

for relative, marker in negative_log_markers:
    require(
        marker in (ROOT / relative).read_text(encoding="utf-8"),
        "Earlier verification record missing: " + relative,
    )

print("PASS: 70 previous negative tests verified by logs")
print("PASS: UESTC form protected; seven gates unverified")

# ------------------------------------------------------
# 5. Validate the closure manifest and report.
# ------------------------------------------------------

REQUIRED_REPORT_TEXT = (
    "165 comparisons from five states, three sampling-noise "
    "seeds, and eleven conditions per paired state/seed group.",
    "the 165 records are not 165 independent robotic "
    "trajectories or tasks.",
    "The reversal emphasizes sensitivity to control semantics.",
    "The categorical input meanings remain unvalidated.",
    "These are 70 research-integrity negative tests across "
    "three prior blocks; they are not 70 robot trials.",
    "Seven training-readiness gates remain unverified.",
    "No qualifying publication entry, completed supervisor "
    "review, committee evaluation, signed approval, or "
    "official university submission has been established",
    "No new pretrained inference, adapter training, or "
    "simulator execution occurred during this review.",
    "No new evidence of improved learned causal faithfulness, "
    "held-out generalization, or benchmark task success "
    "was generated.",
    "the final documentation and Git checkpoint "
    "remain pending.",
)


def validate(manifest, report):

    require(
        manifest["schema_version"]
        == "day16_block4_closure_review_v1",
        "Invalid closure schema",
    )

    require(
        manifest["scheduled_research_date"] == "2026-10-01"
        and manifest["actual_preparation_date"] == "2026-10-02",
        "Incorrect research execution dates",
    )

    require(
        manifest["starting_commit"] == "c573e77",
        "Incorrect Block 4 starting checkpoint",
    )

    require(
        manifest["completed_block_commits"]
        == EXPECTED_COMMITS,
        "Incorrect previous checkpoint chain",
    )

    require(
        manifest["block4_status"]
        == "prepared_pending_independent_verification",
        "Premature or incorrect review status",
    )

    require(
        manifest["report_path"]
        == str(REPORT.relative_to(ROOT)),
        "Unexpected closure report path",
    )

    require(
        manifest["report_sha256"] == sha_text(report),
        "Closure report fingerprint differs",
    )

    sources = manifest["source_file_sha256"]

    require(
        set(sources) == EXPECTED_SOURCES,
        "Missing or invented closure evidence sources",
    )

    for name, fingerprint in sources.items():
        require(
            sha_file(ROOT / name) == fingerprint,
            "Closure source fingerprint mismatch: " + name,
        )

    require(
        manifest["original_form_path"]
        == block2["original_form_path"],
        "University form path differs",
    )

    require(
        manifest["original_form_sha256"]
        == sha_file(original_form),
        "Original form fingerprint differs",
    )

    for key, value in (
        ("historical_comparison_rows", 165),
        ("historical_paired_groups", 15),
        ("historical_state_count", 5),
        ("historical_noise_seed_count", 3),
        ("historical_conditions_per_group", 11),
    ):
        require(
            type(manifest[key]) is int
            and manifest[key] == value,
            "Incorrect experiment denominator: " + key,
        )

    measured = manifest["recomputed_historical_metrics"]

    require(
        set(measured) == set(computed_metrics),
        "Historical metric schema differs",
    )

    for key, expected in computed_metrics.items():
        if "positive_groups" in key:
            require(
                type(measured[key]) is int
                and measured[key] == expected,
                "Incorrect paired sign count: " + key,
            )
        else:
            close(
                measured[key],
                expected,
                "Historical measurement: " + key,
            )

    require(
        manifest["real_checkpoint_inferences_by_experiment"]
        == EXPECTED_COUNTS,
        "Real-checkpoint population differs",
    )

    require(
        type(manifest["real_checkpoint_inferences_total"])
        is int
        and manifest["real_checkpoint_inferences_total"] == 11,
        "Real-checkpoint inference total differs",
    )

    checkpoint = manifest["recomputed_checkpoint_metrics"]

    require(
        set(checkpoint) == set(computed_checkpoint),
        "Real-checkpoint metric schema differs",
    )

    for key, expected in computed_checkpoint.items():
        close(
            checkpoint[key],
            expected,
            "Checkpoint measurement: " + key,
            atol=1e-12,
        )

    require(
        manifest["prior_negative_tests_by_block"]
        == {
            "block1": 21,
            "block2": 20,
            "block3": 29,
        },
        "Earlier negative-test record differs",
    )

    require(
        manifest["reasoning_fields"]
        == ["q", "e", "rho", "u", "g"],
        "Incorrect reasoning-field schema",
    )

    require(
        manifest["gripper_intention_in_u"] is True,
        "Gripper intention moved outside u",
    )

    require(
        manifest["training_readiness_gates"]
        == block3["training_readiness_gates"],
        "Training readiness differs from previous evidence",
    )

    require(
        set(manifest["training_readiness_gates"])
        == EXPECTED_GATES
        and all(
            state == "unverified"
            for state
            in manifest["training_readiness_gates"].values()
        ),
        "Training readiness asserted without evidence",
    )

    for key in (
        "supervisor_review_confirmed",
        "official_midterm_submission_confirmed",
        "qualifying_publication_confirmed",
        "real_adapter_training_completed",
        "learned_faithfulness_improvement_demonstrated",
        "heldout_generalization_demonstrated",
        "benchmark_task_success_improvement_demonstrated",
    ):
        require(
            manifest[key] is False,
            "Unsupported publication, research, or approval claim: "
            + key,
        )

    for key in (
        "additional_model_inferences",
        "additional_adapter_training_steps",
        "additional_simulator_actions",
    ):
        require(
            type(manifest[key]) is int
            and manifest[key] == 0,
            "Unsupported experimental execution: " + key,
        )

    positions = []

    for heading in HEADINGS:
        require(
            report.count(heading + "\n") == 1,
            "Missing or duplicated report heading: " + heading,
        )
        positions.append(report.index(heading))

    require(
        positions == sorted(positions),
        "Closure report sections are out of order",
    )

    content = normalized(report)

    for phrase in REQUIRED_REPORT_TEXT:
        require(
            phrase in content,
            "Missing scientific qualification: " + phrase,
        )

    require(
        "21/21 negative tests passed." in content
        and "20/20 negative tests passed." in content
        and "29/29 negative tests passed." in content,
        "Prior verification results misrepresented",
    )

    formatted = (
        f'{computed_metrics["semantic_mean_action_l2"]:.10f}',
        f'{computed_metrics["surface_mean_action_l2"]:.10f}',
        f'{computed_metrics["three_control_mean_translation_contrast"]:+.10f}',
        f'{computed_metrics["two_control_mean_translation_contrast"]:+.10f}',
        f'{computed_checkpoint["normalized_probe_activation_l2"]:.12f}',
        f'{computed_checkpoint["normalized_reasoning_id_change_l2"]:.12f}',
    )

    for value in formatted:
        require(
            value in content,
            "Missing or altered reported result: " + value,
        )

    require(
        "with 0/15 positive groups." in content
        and "with 14/15 positive groups." in content,
        "Paired-control sign count missing or altered",
    )


manifest = load(
    "outputs/day16/10_catchup_closure_manifest.json"
)

report = REPORT.read_text(encoding="utf-8")

validate(manifest, report)

print("PASS: 18/18 closure evidence fingerprints")
print("PASS: numerical results agree with archived vectors")
print("PASS: document and experiment scope qualifications")
print("PASS: chronological and administrative boundaries")

# ------------------------------------------------------
# 6. Negative tests, using in-memory copies only.
# ------------------------------------------------------

negative_tests = []


def mutate_record(label, modify):
    changed = copy.deepcopy(manifest)
    modify(changed)
    negative_tests.append((label, changed, report))


def mutate_report(label, old, new):
    pattern = r"\s+".join(
        re.escape(part)
        for part in old.split()
    )

    altered, count = re.subn(
        pattern,
        lambda _: new,
        report,
    )

    require(
        count == 1,
        "Invalid corruption-test target: " + label,
    )

    changed = copy.deepcopy(manifest)

    # Update the outer hash to force substantive validation.
    changed["report_sha256"] = sha_text(altered)

    negative_tests.append((label, changed, altered))


mutate_record(
    "wrong starting commit",
    lambda m: m.update(starting_commit="0000000"),
)

mutate_record(
    "backdated catch-up work",
    lambda m: m.update(actual_preparation_date="2026-10-01"),
)

mutate_record(
    "premature Block 4 completion",
    lambda m: m.update(block4_status="approved_and_submitted"),
)

mutate_record(
    "altered Block 2 Git checkpoint",
    lambda m: m["completed_block_commits"].update(
        block2="0000000"
    ),
)

mutate_record(
    "removed source evidence",
    lambda m: m["source_file_sha256"].pop(
        "outputs/day12/03_multiseed_verified_aggregate.json"
    ),
)

mutate_record(
    "corrupted experimental evidence hash",
    lambda m: m["source_file_sha256"].update({
        "outputs/day14/06_real_fixed_probe_inference.json":
            "0" * 64
    }),
)

mutate_record(
    "wrong original university form",
    lambda m: m.update(original_form_sha256="0" * 64),
)

mutate_record(
    "inflated action comparisons",
    lambda m: m.update(historical_comparison_rows=1000),
)

mutate_record(
    "inflated paired groups",
    lambda m: m.update(historical_paired_groups=165),
)

mutate_record(
    "wrong state count",
    lambda m: m.update(historical_state_count=15),
)

mutate_record(
    "wrong seed count",
    lambda m: m.update(historical_noise_seed_count=5),
)

mutate_record(
    "wrong condition count",
    lambda m: m.update(historical_conditions_per_group=10),
)

mutate_record(
    "fabricated semantic action magnitude",
    lambda m: m["recomputed_historical_metrics"].update(
        semantic_mean_action_l2=0.999
    ),
)

mutate_record(
    "reversed three-control result",
    lambda m: m["recomputed_historical_metrics"].update(
        three_control_mean_translation_contrast=0.5
    ),
)

mutate_record(
    "fabricated paired positive groups",
    lambda m: m["recomputed_historical_metrics"].update(
        two_control_positive_groups=15
    ),
)

mutate_record(
    "inflated fixed-probe inference count",
    lambda m: m["real_checkpoint_inferences_by_experiment"].update(
        fixed_probe=11
    ),
)

mutate_record(
    "wrong checkpoint inference total",
    lambda m: m.update(
        real_checkpoint_inferences_total=6
    ),
)

mutate_record(
    "corrupted real-checkpoint measurement",
    lambda m: m["recomputed_checkpoint_metrics"].update(
        normalized_probe_activation_l2=0.999
    ),
)

mutate_record(
    "fabricated Block 1 negative tests",
    lambda m: m["prior_negative_tests_by_block"].update(
        block1=999
    ),
)

mutate_record(
    "invented sixth reasoning field",
    lambda m: m["reasoning_fields"].append("gripper"),
)

mutate_record(
    "gripper excluded from u",
    lambda m: m.update(gripper_intention_in_u=False),
)

mutate_record(
    "training readiness fabricated",
    lambda m: m["training_readiness_gates"].update(
        G4_native_training_loss="verified"
    ),
)

mutate_record(
    "missing annotation gate",
    lambda m: m["training_readiness_gates"].pop(
        "G2_ground_truth_annotations"
    ),
)

for label, field in (
    ("fabricated supervisor review", "supervisor_review_confirmed"),
    ("fabricated official submission", "official_midterm_submission_confirmed"),
    ("fabricated qualifying publication", "qualifying_publication_confirmed"),
    ("fabricated actual adapter training", "real_adapter_training_completed"),
    (
        "fabricated learned faithfulness improvement",
        "learned_faithfulness_improvement_demonstrated",
    ),
    (
        "fabricated held-out generalization",
        "heldout_generalization_demonstrated",
    ),
    (
        "fabricated task-success improvement",
        "benchmark_task_success_improvement_demonstrated",
    ),
):
    mutate_record(
        label,
        lambda m, field=field: m.update({field: True}),
    )

for label, field in (
    ("fabricated new model inferences", "additional_model_inferences"),
    (
        "fabricated new training steps",
        "additional_adapter_training_steps",
    ),
    ("fabricated simulator activity", "additional_simulator_actions"),
):
    mutate_record(
        label,
        lambda m, field=field: m.update({field: 100}),
    )

mutate_report(
    "inflated independence of comparisons",
    "the 165 records are not 165 independent robotic "
    "trajectories or tasks.",
    "the 165 records are independent robotic trajectories.",
)

mutate_report(
    "fabricated validation of synthetic reasoning",
    "The categorical input meanings remain unvalidated.",
    "The categorical input meanings are validated.",
)

mutate_report(
    "negative tests treated as robot trials",
    "they are not 70 robot trials.",
    "they represent 70 successful robot trials.",
)

mutate_report(
    "premature readiness assertion",
    "Seven training-readiness gates remain unverified.",
    "All seven training-readiness gates are verified.",
)

mutate_report(
    "invented official approval",
    "No qualifying publication entry, completed supervisor "
    "review, committee evaluation, signed approval, or official "
    "university submission has been established by these audits.",
    "The supervisor and university have approved the submission.",
)

mutate_report(
    "invented research execution",
    "No new pretrained inference, adapter training, or "
    "simulator execution occurred during this review.",
    "New pretrained inference and real adapter training occurred.",
)

mutate_report(
    "fabricated learned benchmark improvement",
    "No new evidence of improved learned causal faithfulness, "
    "held-out generalization, or benchmark task success "
    "was generated.",
    "Improved faithfulness and benchmark success were established.",
)

mutate_report(
    "closure presented as committed prematurely",
    "the final documentation and Git checkpoint remain pending.",
    "the final Git checkpoint has already been completed.",
)

for label, corrupted_manifest, corrupted_report in negative_tests:
    try:
        validate(corrupted_manifest, corrupted_report)
    except (ValueError, KeyError, TypeError):
        print("PASS rejected:", label)
    else:
        raise AssertionError(
            "Invalid research claim was accepted: " + label
        )

# ------------------------------------------------------
# 7. Final read-only integrity checks.
# ------------------------------------------------------

require(
    sha_file(REPORT) == manifest["report_sha256"],
    "Closure report unexpectedly modified",
)

require(
    sha_file(original_form) == block2["original_form_sha256"],
    "University form unexpectedly modified",
)

for name, fingerprint in manifest["source_file_sha256"].items():
    require(
        sha_file(ROOT / name) == fingerprint,
        "Evidence changed during verification",
    )

print()
print("Historical action records: 165/165 PASS")
print("Paired state/seed groups: 15/15 PASS")
print("Real-checkpoint measurements: 4/4 PASS")
print("Closure source fingerprints: 18/18 PASS")
print(
    "Independent negative tests:",
    f"{len(negative_tests)}/{len(negative_tests)} PASS",
)
print("Previous Block 1–3 negative tests: 70 verified")
print("Training-readiness gates: 7/7 UNVERIFIED")
print("Original UESTC form: unchanged")
print("New model inference/training/simulator actions: 0")
print("DAY 16 BLOCK 4 INDEPENDENT VERIFICATION: PASS")
