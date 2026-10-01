"""
Day 16 Block 3 — Document the verified adapter protocol.

Scheduled date: 2026-10-01
Actual catch-up preparation: 2026-10-02

Documentation only. Preserves historical experiments,
the original UESTC form, and failed-generator logs.
"""

import hashlib
import json
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

MANIFEST = ROOT / (
    "outputs/day16/07_adapter_training_protocol_manifest.json"
)

PROTOCOL = ROOT / (
    "notes/day16_block3_adapter_training_protocol.md"
)

VERIFICATION = ROOT / (
    "outputs/day16/08_adapter_training_protocol_verification.txt"
)

INITIAL_FAILURE = ROOT / (
    "outputs/day16/07_adapter_training_protocol_initial_failure.txt"
)

INDEX_FAILURE = ROOT / (
    "outputs/day16/07_adapter_training_protocol_index_failure.txt"
)

NOTE = ROOT / (
    "notes/day16_block3_adapter_protocol_interpretation.md"
)

DAILY = ROOT / "reports/daily/2026-10-01_catchup.md"

LEDGER = ROOT / "notes/paper1/claim_evidence_ledger.md"

DAILY_HEADING = (
    "## Block 3 — Verified Adapter Training Protocol"
)

LEDGER_HEADING = (
    "## Day 16 Block 3 — Adapter Training Protocol"
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def git(*args):
    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
    )


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return path.read_text(encoding="utf-8")


def create_once(path, content):
    if path.exists():
        require(
            read(path) == content,
            "Existing note differs: " + str(path),
        )
        print("Already correct:", path.relative_to(ROOT))
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        print("Created:", path.relative_to(ROOT))


def append_once(path, heading, section):
    relative = str(path.relative_to(ROOT))

    original = git(
        "show", "HEAD:" + relative
    ).decode("utf-8")

    expected = (
        original.rstrip("\n")
        + "\n\n"
        + section.strip()
        + "\n"
    )

    existing = read(path)

    require(
        original.count(heading) == 0,
        "Section unexpectedly exists at starting checkpoint",
    )

    if existing == original:
        path.write_text(expected, encoding="utf-8")
        print("Updated:", relative)

    else:
        require(
            existing == expected,
            "Unexpected changes in existing research record: "
            + relative,
        )

        print("Already recorded:", relative)

    require(
        read(path).count(heading) == 1,
        "Documentation section repeated",
    )


print("=" * 76)
print("DAY 16 BLOCK 3 — RESEARCH DOCUMENTATION")
print("=" * 76)

# 1. Verify the starting Git checkpoint.

require(
    git("branch", "--show-current").decode().strip()
    == "main",
    "Expected Git main branch",
)

require(
    git("rev-parse", "--short", "HEAD").decode().strip()
    == "d11b139",
    "Unexpected starting commit",
)

require(
    git("rev-parse", "--short", "origin/main").decode().strip()
    == "d11b139",
    "Git remote-tracking checkpoint differs",
)

require(
    subprocess.run(
        ["git", "diff", "--cached", "--quiet"],
        cwd=ROOT,
    ).returncode == 0,
    "Unexpected staged changes",
)

# 2. Reject unrelated working-tree modifications.

allowed = {
    "?? experiments/day16/07_generate_adapter_training_protocol.py",
    "?? experiments/day16/08_verify_adapter_training_protocol.py",
    "?? experiments/day16/09_document_adapter_training_protocol.py",
    "?? notes/day16_block3_adapter_training_protocol.md",
    "?? notes/day16_block3_adapter_protocol_interpretation.md",
    "?? outputs/day16/07_adapter_training_protocol_generation.txt",
    "?? outputs/day16/07_adapter_training_protocol_initial_failure.txt",
    "?? outputs/day16/07_adapter_training_protocol_index_failure.txt",
    "?? outputs/day16/07_adapter_training_protocol_manifest.json",
    "?? outputs/day16/08_adapter_training_protocol_verification.txt",
    "?? outputs/day16/09_adapter_protocol_documentation.txt",
    " M reports/daily/2026-10-01_catchup.md",
    " M notes/paper1/claim_evidence_ledger.md",
}

changes = {
    item.decode()
    for item in git(
        "status", "--porcelain=v1",
        "--untracked-files=all", "-z"
    ).split(b"\0")
    if item
}

require(
    changes <= allowed,
    "Unexpected working-tree changes: "
    + repr(sorted(changes - allowed)),
)

# 3. Verify Block 3's manifest and protocol.

manifest = json.loads(read(MANIFEST))
verification = read(VERIFICATION)

require(
    manifest["schema_version"]
    == "day16_block3_training_protocol_v1",
    "Unexpected protocol manifest schema",
)

require(
    manifest["starting_commit"] == "d11b139",
    "Incorrect protocol evidence checkpoint",
)

require(
    manifest["scheduled_research_date"] == "2026-10-01"
    and manifest["actual_preparation_date"] == "2026-10-02",
    "Incorrect research chronology",
)

require(
    digest(PROTOCOL) == manifest["protocol_sha256"],
    "Protocol fingerprint mismatch",
)

sources = manifest["source_file_sha256"]

require(len(sources) == 13, "Expected 13 protocol sources")

for relative, expected in sources.items():
    require(
        digest(ROOT / relative) == expected,
        "Evidence source changed: " + relative,
    )

require(
    manifest["historical_real_inferences_by_experiment"]
    == {
        "original_baseline": 2,
        "zero_adapter": 3,
        "fixed_probe": 6,
    },
    "Unexpected Day 14 inference breakdown",
)

require(
    manifest["historical_real_inferences_total"] == 11,
    "Unexpected combined inference count",
)

require(
    manifest["field_names"] == ["q", "e", "rho", "u", "g"]
    and manifest["gripper_intention_in_u"] is True,
    "Reasoning field representation changed",
)

gates = manifest["training_readiness_gates"]

require(
    len(gates) == 7
    and all(v == "unverified" for v in gates.values()),
    "Training readiness cannot yet be asserted",
)

require(
    manifest["training_protocol_is_design_only"] is True,
    "Protocol must remain design-only",
)

for field in (
    "actual_pretrained_policy_training_completed",
    "learned_faithfulness_improvement_demonstrated",
    "heldout_generalization_demonstrated",
    "benchmark_task_success_improvement_demonstrated",
):
    require(
        manifest[field] is False,
        "Unsupported research claim: " + field,
    )

for field in (
    "additional_model_inferences",
    "additional_adapter_training_steps",
    "additional_simulator_actions",
):
    require(
        type(manifest[field]) is int
        and manifest[field] == 0,
        "Unverified research execution: " + field,
    )

require(
    "DAY 16 BLOCK 3 INDEPENDENT VERIFICATION: PASS"
    in verification,
    "Independent protocol verification missing",
)

require(
    "Independent negative tests: 29/29 PASS"
    in verification,
    "Independent negative tests incomplete",
)

# Preserve the diagnostic history.
require(
    INITIAL_FAILURE.is_file()
    and INDEX_FAILURE.is_file(),
    "A generator failure log is missing",
)

require(
    "Unexpected historical real-model inference count"
    in read(INITIAL_FAILURE),
    "Initial generator failure was not preserved",
)

require(
    "Zero-adapter source changed during drafting"
    in read(INDEX_FAILURE),
    "Index-related generator failure was not preserved",
)

print("PASS: protocol provenance 13/13")
print("PASS: independent negative tests 29/29")
print("PASS: original debugging failure logs preserved")

# 4. Recheck older evidence manifests.

for relative, expected_count in (
    ("outputs/day15/04_methodology_source_manifest.json", 17),
    ("outputs/day15/07_results_source_manifest.json", 12),
    ("outputs/day15/10_consolidation_manifest.json", 8),
    ("outputs/day16/04_midterm_sections_manifest.json", 6),
):
    record = json.loads(read(ROOT / relative))
    hashes = record["source_file_sha256"]

    require(
        len(hashes) == expected_count,
        "Incorrect historical manifest length",
    )

    for path, expected_hash in hashes.items():
        require(
            digest(ROOT / path) == expected_hash,
            "Historical evidence changed: " + path,
        )

    print(f"PASS: older source fingerprints {expected_count}/{expected_count}")

# 5. Protect the original university document.

midterm = json.loads(read(
    ROOT / "outputs/day16/04_midterm_sections_manifest.json"
))

original_form = ROOT / midterm["original_form_path"]

require(
    digest(original_form) == midterm["original_form_sha256"],
    "Original UESTC Word form changed",
)

require(
    subprocess.run(
        [
            "git", "check-ignore", "-q", "--",
            midterm["original_form_path"],
        ],
        cwd=ROOT,
    ).returncode == 0,
    "Original UESTC form is no longer excluded from Git",
)

# 6. Write the scientific interpretation.

note = """# Day 16 Block 3 — Adapter Training Protocol Review

**Scheduled date:** October 1, 2026.

**Actual catch-up preparation:** October 2, 2026.

**Starting Git checkpoint:** `d11b139`.

## Research objective

Define a reproducible and scientifically reviewable
protocol for training and evaluating a reasoning-conditioned
adapter with a pretrained VLA policy.

## Verified implementation foundation

The repository contains `ReasoningStateAdapter`,
`inject_reasoning_at_state_projection`, and the
fixed-probe adapter factory.

The Day 13 toy-backbone optimization experiment
established an isolated adapter-training smoke test.

It did not establish compatibility with the actual
SmolVLA training objective.

The Day 14 historical records contain:
- 2 baseline model inferences.
- 3 zero-adapter integration inferences.
- 6 fixed, untrained probe inferences.

These are 11 historical inferences across three
distinct experiments, not 11 fixed-probe inferences.

## Protocol contribution

The new 13-section protocol defines:

- Five reasoning fields `(q, e, rho, u, g)`,
  with gripper intention incorporated into `u`.
- Ground-truth annotation provenance and decision-time
  validity rules.
- Episode-grouped train/validation/test splits.
- Native policy-loss integration requirements.
- Frozen-backbone and adapter-only optimization checks.
- Baselines, shuffled-reasoning controls and ablations.
- Offline semantic evaluation and separate
  closed-loop robotic task-success experiments.
- Reproducibility requirements and seven readiness gates.

## Readiness assessment

All seven readiness gates remain UNVERIFIED.

The availability of a semantically reviewed annotation
dataset has not been established.

The real pretrained policy's training-loss gradient
path has not been validated for this adapter.

No real pretrained-policy adapter training was performed
during this block.

No newly demonstrated improvement in causal
reasoning–action faithfulness, held-out
generalization, or benchmark task success is claimed.

## Independent checks

- Thirteen protocol evidence fingerprints verified.
- Historical inference counts independently reconciled.
- Five reasoning fields confirmed.
- Seven readiness gates marked unverified.
- Twenty-nine deliberate negative tests rejected.
- Historical university-form and experimental
  evidence preserved.

Two earlier generator failures were preserved:
an experiment-count indexing error and a subsequent
source-list positional indexing error. Both concerned
protocol-generation logic rather than alterations to
the archived experimental results.

## Research execution scope

Additional pretrained-model inferences: 0.

Additional adapter-training steps: 0.

Additional simulator actions: 0.

**Status:** Independently verified design protocol,
pending the Block 3 Git checkpoint.
"""

daily_section = f"""{DAILY_HEADING}

**Actual catch-up execution:** October 2, 2026.

- Generated a 13-section protocol for reasoning-conditioned
  VLA adapter training and evaluation.
- Grounded the design in existing repository implementation
  and the archived Day 13–14 experiment records.
- Verified the combined historical inference count:
  baseline 2, zero adapter 3, fixed probe 6.
- Preserved the five-field reasoning representation;
  gripper intention remains inside `u`.
- Specified reviewed annotations, trajectory-level
  leakage controls, native training-loss integration,
  frozen-backbone checks, matched baselines,
  and offline versus closed-loop evaluation.
- Kept seven of seven training-readiness gates unverified.
- Passed 29/29 independent negative tests.
- Preserved both corrected generator failure logs.
- Performed no new model inference, adapter training,
  or simulator actions.

**Scientific boundary:** This is a verified protocol,
not an executed real-model training experiment.
No new improvement in faithfulness or task success
has been demonstrated.

**Block 3:** Verified, pending Git checkpoint.

**Block 4:** Not yet completed.
"""

ledger_section = f"""{LEDGER_HEADING}

**Scheduled research date:** October 1, 2026.

**Actual preparation:** October 2, 2026.

**Claim:** A reproducible adapter-training and evaluation
protocol has been developed and independently checked.

**Protocol:**
`notes/day16_block3_adapter_training_protocol.md`

**Manifest:**
`outputs/day16/07_adapter_training_protocol_manifest.json`

**Independent verification:**
`outputs/day16/08_adapter_training_protocol_verification.txt`

**Implementation foundation:** Existing learned adapter,
fixed probe, toy-training test, and real-checkpoint
baseline/identity/sensitivity records.

**Experimental denominator:** Two baseline, three
zero-adapter, and six fixed-probe historical inferences.

**Integrity:** Thirteen source fingerprints verified
and 29/29 deliberate negative tests passed.

**Readiness:** Seven unverified gates covering
field semantics, annotations, splits, native loss,
parameter isolation, controls, and compute.

**Unsupported conclusions:** Real pretrained-policy
adapter training completed; improved learned causal
faithfulness; held-out generalization; improved
closed-loop task success.

**New research execution:** Zero model inferences,
zero adapter-training steps, and zero simulator actions.

**Administrative boundary:** This protocol is separate
from the original university midterm form and does
not imply university review or approval.
"""

create_once(NOTE, note)

append_once(
    DAILY,
    DAILY_HEADING,
    daily_section,
)

append_once(
    LEDGER,
    LEDGER_HEADING,
    ledger_section,
)

# 7. Verify that documentation did not change evidence.

require(
    digest(PROTOCOL) == manifest["protocol_sha256"],
    "Protocol changed during documentation",
)

require(
    digest(original_form) == midterm["original_form_sha256"],
    "Original Word form changed during documentation",
)

for relative, expected_hash in sources.items():
    require(
        digest(ROOT / relative) == expected_hash,
        "Research source changed during documentation: "
        + relative,
    )

print()
print("PASS: research interpretation note created")
print("PASS: daily research report updated once")
print("PASS: claim-evidence ledger updated once")
print("PASS: original UESTC form unchanged")
print("PASS: all 13 protocol-source fingerprints preserved")
print("PASS: no additional experimental execution")
print("DAY 16 BLOCK 3 DOCUMENTATION: PASS")
