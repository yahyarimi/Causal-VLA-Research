"""
Day 17 Block 4: independent research-closure verification.

Scheduled research date: 2026-10-02
Actual catch-up date: 2026-10-05

Checks committed evidence, original source fingerprints,
the closure report, and deliberately corrupted copies
of the manifest.

No model inference, adapter training, or simulation.
"""

import copy
import hashlib
import json
import re
import subprocess
from pathlib import Path

from jsonschema import Draft202012Validator


ROOT = Path(__file__).resolve().parents[2]

MANIFEST = "outputs/day17/10_day17_closure_manifest.json"
REPORT = "reports/daily/2026-10-02_closure_summary.md"

LOGS = {
    "block1": (
        "outputs/day17/02_annotation_contract_verification.txt",
        53,
        "DAY 17 BLOCK 1 INDEPENDENT VERIFICATION: PASS",
    ),
    "block2": (
        "outputs/day17/05_libero_feasibility_verification.txt",
        45,
        "DAY 17 BLOCK 2 INDEPENDENT VERIFICATION: PASS",
    ),
    "block3": (
        "outputs/day17/08_split_design_verification.txt",
        53,
        "DAY 17 BLOCK 3 INDEPENDENT VERIFICATION: PASS",
    ),
}

SOURCES = {
    "outputs/day16/10_catchup_closure_manifest.json",
    "outputs/day17/01_annotation_contract_manifest.json",
    "outputs/day17/02_annotation_contract_verification.txt",
    "schemas/reasoning/day17_annotation_v1.schema.json",
    "examples/day17/synthetic_annotation_fixture_v1.json",
    "outputs/day17/04_libero_feasibility_audit.json",
    "outputs/day17/05_libero_feasibility_verification.txt",
    "reports/datasets/day17_libero_annotation_feasibility.md",
    "outputs/day17/07_split_design_manifest.json",
    "outputs/day17/08_split_design_verification.txt",
    "examples/day17/synthetic_episode_groups_v1.json",
    "notes/day17_block3_trajectory_split_protocol.md",
}

EXPECTED_COMMITS = {
    "block1": "0526459",
    "block2": "f11cf88",
    "block3": "9d2006e",
}

EXPECTED_TESTS = {
    "block1": 53,
    "block2": 45,
    "block3": 53,
    "total": 151,
}

EXPECTED_QUOTAS = {
    "train": 11,
    "validation": 2,
    "test": 3,
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=ROOT
    ).decode().strip()


def read(relative):
    return (ROOT / relative).read_text(
        encoding="utf-8"
    )


def load(relative):
    return json.loads(read(relative))


def sha(relative):
    return hashlib.sha256(
        (ROOT / relative).read_bytes()
    ).hexdigest()


print("=" * 74)
print("DAY 17 BLOCK 4 — INDEPENDENT CLOSURE VERIFICATION")
print("=" * 74)

# ----------------------------------------------------
# 1. Exact research checkpoint.
# ----------------------------------------------------

require(
    git("branch", "--show-current") == "main",
    "Unexpected Git branch",
)

for reference in ("HEAD", "origin/main"):
    require(
        git("rev-parse", "--short", reference)
        == "9d2006e",
        "Incorrect starting commit",
    )

require(
    subprocess.run(
        ["git", "diff", "--quiet"],
        cwd=ROOT,
    ).returncode == 0,
    "Unexpected tracked changes",
)

require(
    subprocess.run(
        ["git", "diff", "--cached", "--quiet"],
        cwd=ROOT,
    ).returncode == 0,
    "Unexpected staged changes",
)

allowed_untracked = {
    "experiments/day17/10_generate_day17_closure.py",
    "experiments/day17/11_verify_day17_closure.py",
    "outputs/day17/10_day17_closure_generation.txt",
    "outputs/day17/10_day17_closure_manifest.json",
    "outputs/day17/11_day17_closure_verification.txt",
    REPORT,
}

untracked = set(filter(
    None,
    git(
        "ls-files", "--others",
        "--exclude-standard"
    ).splitlines(),
))

require(
    untracked <= allowed_untracked,
    "Unexpected untracked files: "
    + repr(sorted(untracked - allowed_untracked)),
)

print("PASS: clean and synchronized Block 3 checkpoint")
print("PASS: Block 4 files isolated")

# ----------------------------------------------------
# 2. Independent source and test reconstruction.
# ----------------------------------------------------

historical_hashes = {
    path: sha(path)
    for path in SOURCES
}

closure16 = load(
    "outputs/day16/10_catchup_closure_manifest.json"
)

block1 = load(
    "outputs/day17/01_annotation_contract_manifest.json"
)
block2 = load(
    "outputs/day17/04_libero_feasibility_audit.json"
)
block3 = load(
    "outputs/day17/07_split_design_manifest.json"
)

gates = closure16["training_readiness_gates"]

require(
    len(gates) == 7
    and all(value == "unverified"
            for value in gates.values()),
    "Historical gates changed",
)

for block in (block1, block2, block3):
    require(
        block["training_readiness_gates"] == gates,
        "Historical readiness inconsistency",
    )

form = closure16["original_form_path"]
form_hash = closure16["original_form_sha256"]

require(
    sha(form) == form_hash,
    "Original university form fingerprint mismatch",
)

require(
    subprocess.run(
        ["git", "check-ignore", "-q", "--", form],
        cwd=ROOT,
    ).returncode == 0,
    "Original university form no longer protected",
)

actual_test_counts = {}

for block_name, (path, expected, marker) in LOGS.items():
    content = read(path)

    require(
        marker in content,
        "Independent verification did not pass: "
        + block_name,
    )

    # Independently count the individual rejection
    # lines, not just the printed PASS total.
    count = len(re.findall(
        r"^PASS rejected(?: provenance)?:",
        content,
        flags=re.MULTILINE,
    ))

    require(
        count == expected,
        "Rejection log count differs: " + block_name,
    )

    actual_test_counts[block_name] = count

actual_test_counts["total"] = sum(
    actual_test_counts.values()
)

require(
    actual_test_counts == EXPECTED_TESTS,
    "Combined negative-test count differs",
)

print("PASS: 12/12 historical research-source fingerprints")
print("PASS: 151/151 individual rejection lines recounted")
print("PASS: original university form protected")

# ----------------------------------------------------
# 3. Independently check historical research scope.
# ----------------------------------------------------

schema = load(
    "schemas/reasoning/day17_annotation_v1.schema.json"
)

annotation = load(
    "examples/day17/synthetic_annotation_fixture_v1.json"
)

Draft202012Validator.check_schema(schema)
Draft202012Validator(schema).validate(annotation)

require(
    set(annotation["reasoning"])
    == {"q", "e", "rho", "u", "g"},
    "Five-field annotation changed",
)

require(
    "gripper_intention"
    in annotation["reasoning"]["u"],
    "Gripper intention is not within u",
)

require(
    block1["real_annotations_accepted"] == 0,
    "Unexpected real annotations in Block 1",
)

require(
    block2["archived_observation_count"] == 5
    and len(block2["archived_observation_records"]) == 5,
    "Incorrect archived observation count",
)

require(
    block2["static_task_assets"][
        "bddl_file_count_inspected"
    ] == 10,
    "Incorrect BDDL inventory",
)

require(
    block2["static_task_assets"][
        "initialization_file_count_inspected"
    ] == 20,
    "Incorrect initialization inventory",
)

require(
    block2["dataset_scan"]["files_scanned"] == 0
    and block2["dataset_scan"]["truncated"] is False,
    "Historical dataset scan changed",
)

require(
    block2["expert_demonstrations_verified"] is False,
    "Expert demonstrations incorrectly verified",
)

synthetic = load(
    "examples/day17/synthetic_episode_groups_v1.json"
)

require(
    len(synthetic["records"]) == 66,
    "Incorrect synthetic record count",
)

require(
    len({
        row["episode_id"]
        for row in synthetic["records"]
    }) == 22,
    "Incorrect synthetic episode count",
)

require(
    len(synthetic["linked_groups"]) == 16,
    "Incorrect synthetic group count",
)

require(
    synthetic["synthetic_group_quotas"]
    == EXPECTED_QUOTAS,
    "Incorrect synthetic allocation",
)

require(
    synthetic["is_real_libero_demonstration"] is False,
    "Synthetic records presented as real",
)

require(
    block3["actual_dataset_split_created"] is False
    and block3["episode_safe_splits_verified"] is False,
    "Actual real-data splits incorrectly claimed",
)

print("PASS: five-field annotation evidence")
print("PASS: five archived initial observations")
print("PASS: ten BDDL and twenty initialization files")
print("PASS: 66 records, 22 episodes and 16 synthetic groups")
print("PASS: no verified expert data or real partitions")

# ----------------------------------------------------
# 4. Independently check report content.
# ----------------------------------------------------

def validate_report(report_text):
    normalized = " ".join(report_text.split())

    required_phrases = (
        "Scheduled research date:** October 2, 2026.",
        "Actual catch-up execution:** October 5, 2026.",
        "Research checkpoint before closure:** `9d2006e`.",
        "Gripper intention is not a sixth field.",
        "Git commit: `0526459`.",
        "Git commit: `f11cf88`.",
        "Git commit: `9d2006e`.",
        "Block 1: 53/53 rejected.",
        "Block 2: 45/45 rejected.",
        "Block 3: 53/53 rejected.",
        "Total: 151/151 rejected.",
        "Real expert-demonstration episodes verified: 0.",
        "Accepted real reasoning annotations: 0.",
        "Actual demonstration dataset splits: none.",
        "New model inference executions: 0.",
        "New adapter optimization steps: 0.",
        "New simulator actions: 0.",
        "All seven training-readiness gates remain unverified.",
        "The original UESTC midterm Word form was not modified or submitted.",
    )

    for phrase in required_phrases:
        require(
            phrase in normalized,
            "Missing or changed report statement: " + phrase,
        )

    gate_names = {
        1: "Field semantics",
        2: "Ground-truth annotations",
        3: "Leakage-safe real splits",
        4: "Native training loss",
        5: "Parameter isolation",
        6: "Controls and metrics",
        7: "Compute and safety",
    }

    for number, name in gate_names.items():
        phrase = (
            f"G{number} — {name}: UNVERIFIED."
        )

        require(
            phrase in normalized,
            "Missing readiness qualification: " + phrase,
        )

    require(
        normalized.count(
            "Git commit: `0526459`."
        ) == 1,
        "Duplicate Block 1 commit reference",
    )

    return True


report = read(REPORT)
validate_report(report)

print("PASS: supervisor-readable report qualifications")
print("PASS: seven explicit unverified gate descriptions")

# ----------------------------------------------------
# 5. Independently validate the closure manifest.
# ----------------------------------------------------

manifest = load(MANIFEST)

EXPECTED_KEYS = {
    "schema_version",
    "scheduled_research_date",
    "actual_preparation_date",
    "starting_commit",
    "block_commits",
    "source_file_sha256",
    "negative_test_counts",
    "reasoning_fields",
    "gripper_intention_in_u",
    "archived_initial_observation_count",
    "libero_spatial_bddl_file_count",
    "libero_spatial_initialization_file_count",
    "inspected_dataset_directory_file_count",
    "synthetic_timestep_records",
    "synthetic_episode_count",
    "synthetic_linked_group_count",
    "synthetic_group_quotas",
    "verified_expert_demonstration_episodes",
    "accepted_real_reasoning_annotations",
    "actual_dataset_split_created",
    "task_success_established",
    "learned_faithfulness_improvement_established",
    "training_readiness_gates",
    "additional_model_inferences",
    "additional_adapter_training_steps",
    "additional_simulator_actions",
    "original_form_path",
    "original_form_sha256",
    "closure_report_path",
    "closure_report_sha256",
    "independent_verification_completed",
    "git_closure_checkpoint",
}


def validate_manifest(candidate):
    require(
        set(candidate) == EXPECTED_KEYS,
        "Unexpected closure-manifest keys",
    )

    require(
        candidate["schema_version"]
        == "day17_block4_closure_manifest_v1",
        "Incorrect closure manifest version",
    )

    require(
        candidate["scheduled_research_date"] == "2026-10-02"
        and candidate["actual_preparation_date"] == "2026-10-05",
        "Incorrect closure chronology",
    )

    require(
        candidate["starting_commit"] == "9d2006e",
        "Incorrect starting checkpoint",
    )

    require(
        candidate["block_commits"] == EXPECTED_COMMITS,
        "Block commit provenance mismatch",
    )

    sources = candidate["source_file_sha256"]

    require(
        set(sources) == SOURCES,
        "Incorrect closure source inventory",
    )

    for path, expected in historical_hashes.items():
        require(
            sources[path] == expected
            and sha(path) == expected,
            "Historical source fingerprint mismatch",
        )

    require(
        candidate["negative_test_counts"]
        == actual_test_counts,
        "Recorded negative-test counts differ from logs",
    )

    require(
        candidate["reasoning_fields"]
        == ["q", "e", "rho", "u", "g"],
        "Five-field representation changed",
    )

    require(
        candidate["gripper_intention_in_u"] is True,
        "Gripper intention incorrectly separated",
    )

    counts = {
        "archived_initial_observation_count": 5,
        "libero_spatial_bddl_file_count": 10,
        "libero_spatial_initialization_file_count": 20,
        "inspected_dataset_directory_file_count": 0,
        "synthetic_timestep_records": 66,
        "synthetic_episode_count": 22,
        "synthetic_linked_group_count": 16,
        "verified_expert_demonstration_episodes": 0,
        "accepted_real_reasoning_annotations": 0,
        "additional_model_inferences": 0,
        "additional_adapter_training_steps": 0,
        "additional_simulator_actions": 0,
    }

    for key, expected in counts.items():
        require(
            type(candidate[key]) is int
            and candidate[key] == expected,
            "Incorrect research count: " + key,
        )

    require(
        candidate["synthetic_group_quotas"]
        == EXPECTED_QUOTAS,
        "Incorrect group quotas",
    )

    for key in (
        "actual_dataset_split_created",
        "task_success_established",
        "learned_faithfulness_improvement_established",
        "independent_verification_completed",
    ):
        require(
            candidate[key] is False,
            "Unsupported scientific claim: " + key,
        )

    require(
        candidate["training_readiness_gates"] == gates,
        "Readiness gate inconsistency",
    )

    require(
        candidate["original_form_path"] == form
        and candidate["original_form_sha256"] == form_hash,
        "Original university form provenance changed",
    )

    require(
        candidate["closure_report_path"] == REPORT
        and candidate["closure_report_sha256"] == sha(REPORT),
        "Closure report provenance mismatch",
    )

    require(
        candidate["git_closure_checkpoint"] == "pending",
        "Generation-stage checkpoint falsely marked complete",
    )

    return True


validate_manifest(manifest)

require(
    "DAY 17 BLOCK 4 CLOSURE GENERATION: PASS"
    in read("outputs/day17/10_day17_closure_generation.txt"),
    "Closure generation did not complete",
)

print("PASS: closure manifest matches committed evidence")
print("PASS: 12 original source fingerprints matched")
print("PASS: generation-stage provenance preserved")

# ----------------------------------------------------
# 6. Deliberate in-memory negative testing.
# ----------------------------------------------------

negative_tests = []


def corrupt(label, fn):
    candidate = copy.deepcopy(manifest)
    fn(candidate)
    negative_tests.append((label, candidate))


corrupt(
    "incorrect manifest version",
    lambda x: x.update(schema_version="invalid"),
)

corrupt(
    "unexpected manifest field",
    lambda x: x.update(fake_result=1),
)

corrupt(
    "wrong scheduled date",
    lambda x: x.update(
        scheduled_research_date="2026-10-01"
    ),
)

corrupt(
    "backdated catch-up execution",
    lambda x: x.update(
        actual_preparation_date="2026-10-02"
    ),
)

corrupt(
    "wrong starting commit",
    lambda x: x.update(starting_commit="0000000"),
)

for block in EXPECTED_COMMITS:
    corrupt(
        "wrong Git provenance " + block,
        lambda x, name=block: x["block_commits"].update(
            {name: "0000000"}
        ),
    )

corrupt(
    "missing source fingerprint",
    lambda x: x["source_file_sha256"].pop(
        next(iter(x["source_file_sha256"]))
    ),
)

corrupt(
    "fabricated source fingerprint",
    lambda x: x["source_file_sha256"].update({
        next(iter(x["source_file_sha256"])):
        "0" * 64
    }),
)

corrupt(
    "invented research source",
    lambda x: x["source_file_sha256"].update(
        {"fake/source.json": "0" * 64}
    ),
)

for block in EXPECTED_TESTS:
    corrupt(
        "incorrect negative-test count " + block,
        lambda x, name=block: x[
            "negative_test_counts"
        ].update({
            name: x["negative_test_counts"][name] + 1
        }),
    )

corrupt(
    "invented sixth reasoning field",
    lambda x: x["reasoning_fields"].append("gripper"),
)

corrupt(
    "incorrect gripper placement",
    lambda x: x.update(
        gripper_intention_in_u=False
    ),
)

count_fields = (
    "archived_initial_observation_count",
    "libero_spatial_bddl_file_count",
    "libero_spatial_initialization_file_count",
    "inspected_dataset_directory_file_count",
    "synthetic_timestep_records",
    "synthetic_episode_count",
    "synthetic_linked_group_count",
    "verified_expert_demonstration_episodes",
    "accepted_real_reasoning_annotations",
    "additional_model_inferences",
    "additional_adapter_training_steps",
    "additional_simulator_actions",
)

for key in count_fields:
    corrupt(
        "fabricated count " + key,
        lambda x, name=key: x.update({
            name: x[name] + 1
        }),
    )

corrupt(
    "fabricated synthetic group quotas",
    lambda x: x["synthetic_group_quotas"].update(
        train=12
    ),
)

for key in (
    "actual_dataset_split_created",
    "task_success_established",
    "learned_faithfulness_improvement_established",
    "independent_verification_completed",
):
    corrupt(
        "premature claim " + key,
        lambda x, name=key: x.update({
            name: True
        }),
    )

for gate in gates:
    corrupt(
        "premature readiness claim " + gate,
        lambda x, name=gate: x[
            "training_readiness_gates"
        ].update({
            name: "verified"
        }),
    )

corrupt(
    "missing readiness gate",
    lambda x: x["training_readiness_gates"].pop(
        next(iter(x["training_readiness_gates"]))
    ),
)

corrupt(
    "incorrect original form path",
    lambda x: x.update(
        original_form_path="fake.docx"
    ),
)

corrupt(
    "incorrect original form fingerprint",
    lambda x: x.update(
        original_form_sha256="0" * 64
    ),
)

corrupt(
    "incorrect closure report path",
    lambda x: x.update(
        closure_report_path="fake.md"
    ),
)

corrupt(
    "incorrect closure report fingerprint",
    lambda x: x.update(
        closure_report_sha256="0" * 64
    ),
)

corrupt(
    "premature Git closure claim",
    lambda x: x.update(
        git_closure_checkpoint="committed"
    ),
)

for label, candidate in negative_tests:
    try:
        validate_manifest(candidate)
    except (ValueError, KeyError, TypeError):
        print("PASS rejected:", label)
    else:
        raise AssertionError(
            "CORRUPTED CLOSURE MANIFEST ACCEPTED: " + label
        )

# Independently test false or omitted report statements.
report_negative_tests = []


def corrupt_report(label, old, replacement):
    require(
        old in report,
        "Missing original report phrase: " + old,
    )

    report_negative_tests.append(
        (label, report.replace(old, replacement, 1))
    )


corrupt_report(
    "fabricated real expert episodes",
    "Real expert-demonstration episodes verified: 0.",
    "Real expert-demonstration episodes verified: 20.",
)

corrupt_report(
    "fabricated accepted annotations",
    "Accepted real reasoning annotations: 0.",
    "Accepted real reasoning annotations: 100.",
)

corrupt_report(
    "fabricated actual dataset splits",
    "Actual demonstration dataset splits: none.",
    "Actual demonstration dataset splits: completed.",
)

corrupt_report(
    "fabricated trained adapter",
    "New adapter optimization steps: 0.",
    "New adapter optimization steps: 1000.",
)

corrupt_report(
    "fabricated inference executions",
    "New model inference executions: 0.",
    "New model inference executions: 100.",
)

corrupt_report(
    "fabricated simulator actions",
    "New simulator actions: 0.",
    "New simulator actions: 100.",
)

corrupt_report(
    "incorrect consolidated test count",
    "Total: 151/151 rejected.",
    "Total: 200/200 rejected.",
)

corrupt_report(
    "fabricated training readiness",
    "All seven training-readiness gates remain unverified.",
    "All seven training-readiness gates are verified.",
)

corrupt_report(
    "changed research execution date",
    "October 5, 2026.",
    "October 2, 2026.",
)

for label, candidate in report_negative_tests:
    try:
        validate_report(candidate)
    except ValueError:
        print("PASS rejected report:", label)
    else:
        raise AssertionError(
            "CORRUPTED CLOSURE REPORT ACCEPTED: " + label
        )

# ----------------------------------------------------
# 7. Final source and repository integrity.
# ----------------------------------------------------

validate_manifest(manifest)
validate_report(report)

for path, expected in historical_hashes.items():
    require(
        sha(path) == expected,
        "Historical source changed during verification",
    )

require(
    sha(form) == form_hash,
    "University form changed during verification",
)

require(
    subprocess.run(
        ["git", "diff", "--quiet"],
        cwd=ROOT,
    ).returncode == 0,
    "Tracked research files modified",
)

print()
print("Historical research sources: 12/12 PASS")
print("Previously recorded negative tests: 151/151 PASS")
print(
    "New closure negative tests:",
    f"{len(negative_tests) + len(report_negative_tests)}/"
    f"{len(negative_tests) + len(report_negative_tests)} PASS"
)
print("Closure report qualifications: PASS")
print("Five reasoning fields: PRESERVED")
print("Real expert demonstrations verified: 0")
print("Real reasoning annotations accepted: 0")
print("Actual dataset splits completed: 0")
print("Training-readiness gates: 7/7 UNVERIFIED")
print("Additional inference/training/simulator actions: 0")
print("Original UESTC Word form: unchanged")
print("DAY 17 BLOCK 4 INDEPENDENT VERIFICATION: PASS")
