"""
Day 17 Block 4 — Document independently verified closure.

Scheduled research: 2026-10-02
Actual catch-up: 2026-10-05

Updates the daily report and Paper 1 claim-evidence
ledger. Preserves the independently verified closure
report, manifest, historical evidence and UESTC form.
"""

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

MANIFEST = "outputs/day17/10_day17_closure_manifest.json"
REPORT = "reports/daily/2026-10-02_closure_summary.md"
GEN_LOG = "outputs/day17/10_day17_closure_generation.txt"
VERIFY_LOG = "outputs/day17/11_day17_closure_verification.txt"

DAILY = "reports/daily/2026-10-02_catchup.md"
LEDGER = "notes/paper1/claim_evidence_ledger.md"
NOTE = "notes/day17_block4_closure_interpretation.md"

LEDGER_HEADING = (
    "## Day 17 Block 4 — "
    "Independently Verified Research Closure"
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def git(*args):
    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
    )


def read(path):
    return (ROOT / path).read_text(
        encoding="utf-8"
    )


def load(path):
    return json.loads(read(path))


def sha(path):
    return hashlib.sha256(
        (ROOT / path).read_bytes()
    ).hexdigest()


def write_once(path, content):
    destination = ROOT / path
    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if destination.exists():
        require(
            read(path) == content,
            "Unexpected existing content: " + path,
        )
        print("Already correct:", path)
    else:
        destination.write_text(
            content,
            encoding="utf-8",
        )
        print("Created:", path)


def update_once(path, original, expected):
    current = read(path)

    if current == original:
        (ROOT / path).write_text(
            expected,
            encoding="utf-8",
        )
        print("Updated:", path)
    else:
        require(
            current == expected,
            "Unexpected existing modifications: " + path,
        )
        print("Already updated:", path)


print("=" * 74)
print("DAY 17 BLOCK 4 — CLOSURE DOCUMENTATION")
print("=" * 74)

# --------------------------------------------------
# 1. Research checkpoint and working-tree isolation.
# --------------------------------------------------

require(
    git("branch", "--show-current")
    .decode().strip() == "main",
    "Unexpected Git branch",
)

for reference in ("HEAD", "origin/main"):
    require(
        git("rev-parse", "--short", reference)
        .decode().strip() == "9d2006e",
        "Unexpected starting checkpoint",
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
    "experiments/day17/12_document_day17_closure.py",
    "outputs/day17/10_day17_closure_generation.txt",
    "outputs/day17/10_day17_closure_manifest.json",
    "outputs/day17/11_day17_closure_verification.txt",
    "outputs/day17/12_day17_closure_documentation.txt",
    REPORT,
    NOTE,
}

allowed_status = (
    {"?? " + path for path in allowed_untracked}
    | {" M " + DAILY, " M " + LEDGER}
)

status = {
    value.decode()
    for value in git(
        "status",
        "--porcelain=v1",
        "--untracked-files=all",
        "-z",
    ).split(b"\0")
    if value
}

require(
    status <= allowed_status,
    "Unexpected working-tree changes: "
    + repr(sorted(status - allowed_status)),
)

print("PASS: correct Block 3 committed baseline")
print("PASS: expected Block 4 files isolated")

# --------------------------------------------------
# 2. Check provenance and independent verification.
# --------------------------------------------------

manifest = load(MANIFEST)
closure16 = load(
    "outputs/day16/10_catchup_closure_manifest.json"
)

require(
    manifest["schema_version"]
    == "day17_block4_closure_manifest_v1",
    "Incorrect closure manifest",
)

require(
    manifest["starting_commit"] == "9d2006e",
    "Incorrect closure starting checkpoint",
)

require(
    manifest["scheduled_research_date"]
    == "2026-10-02"
    and manifest["actual_preparation_date"]
    == "2026-10-05",
    "Incorrect catch-up chronology",
)

require(
    manifest["block_commits"] == {
        "block1": "0526459",
        "block2": "f11cf88",
        "block3": "9d2006e",
    },
    "Incorrect preceding Block commits",
)

require(
    manifest["negative_test_counts"] == {
        "block1": 53,
        "block2": 45,
        "block3": 53,
        "total": 151,
    },
    "Historical negative-test count mismatch",
)

sources = manifest["source_file_sha256"]

require(
    len(sources) == 12,
    "Incorrect source inventory",
)

for path, expected_hash in sources.items():
    require(
        sha(path) == expected_hash,
        "Historical source fingerprint mismatch: " + path,
    )

require(
    manifest["closure_report_path"] == REPORT
    and manifest["closure_report_sha256"] == sha(REPORT),
    "Closure report fingerprint changed",
)

require(
    "DAY 17 BLOCK 4 CLOSURE GENERATION: PASS"
    in read(GEN_LOG),
    "Closure generation did not pass",
)

verification = read(VERIFY_LOG)

require(
    "DAY 17 BLOCK 4 INDEPENDENT VERIFICATION: PASS"
    in verification,
    "Closure independent verification did not pass",
)

require(
    "Previously recorded negative tests: 151/151 PASS"
    in verification,
    "Historical negative-test audit incomplete",
)

require(
    "New closure negative tests: 56/56 PASS"
    in verification,
    "Closure negative-test audit incomplete",
)

# Count each rejection entry independently.
rejection_lines = [
    line
    for line in verification.splitlines()
    if (
        line.startswith("PASS rejected: ")
        or line.startswith("PASS rejected report: ")
    )
]

require(
    len(rejection_lines) == 56,
    "Closure rejection-line count differs",
)

print("PASS: 12/12 source fingerprints")
print("PASS: prior 151/151 recorded negative tests")
print("PASS: new 56/56 closure negative tests")
print("PASS: 207 total Day 17 negative integrity tests")

# --------------------------------------------------
# 3. Protect scientific limitations and UESTC form.
# --------------------------------------------------

require(
    manifest["reasoning_fields"]
    == ["q", "e", "rho", "u", "g"],
    "Incorrect reasoning fields",
)

require(
    manifest["gripper_intention_in_u"] is True,
    "Gripper intention separated incorrectly",
)

require(
    manifest["verified_expert_demonstration_episodes"]
    == 0,
    "Unsupported expert demonstrations",
)

require(
    manifest["accepted_real_reasoning_annotations"]
    == 0,
    "Unsupported accepted real annotations",
)

for key in (
    "actual_dataset_split_created",
    "task_success_established",
    "learned_faithfulness_improvement_established",
    "independent_verification_completed",
):
    require(
        manifest[key] is False,
        "Unsupported research claim: " + key,
    )

require(
    manifest["git_closure_checkpoint"] == "pending",
    "Generation-stage manifest was rewritten",
)

gates = manifest["training_readiness_gates"]

require(
    gates == closure16["training_readiness_gates"]
    and len(gates) == 7
    and all(v == "unverified" for v in gates.values()),
    "Training readiness incorrectly promoted",
)

for key in (
    "additional_model_inferences",
    "additional_adapter_training_steps",
    "additional_simulator_actions",
):
    require(
        type(manifest[key]) is int
        and manifest[key] == 0,
        "Unexpected experimental activity",
    )

form = closure16["original_form_path"]

require(
    sha(form) == closure16["original_form_sha256"],
    "Original university Word form changed",
)

require(
    subprocess.run(
        ["git", "check-ignore", "-q", "--", form],
        cwd=ROOT,
    ).returncode == 0,
    "Original university Word form no longer ignored",
)

print("PASS: scientific limitations preserved")
print("PASS: all seven readiness gates unverified")
print("PASS: original UESTC form unchanged")

# --------------------------------------------------
# 4. Create interpretation note.
# --------------------------------------------------

note = """# Day 17 Block 4 — Research Closure Interpretation

**Scheduled research date:** October 2, 2026.

**Actual catch-up execution:** October 5, 2026.

**Starting Git checkpoint:** `9d2006e`.

## Consolidated outcome

Three preceding Day 17 research blocks were
committed and independently verified:

- Block 1, `0526459`: five-field annotation contract.
- Block 2, `f11cf88`: LIBERO data feasibility.
- Block 3, `9d2006e`: synthetic grouped split design.

Block 4 generated a supervisor-readable research
closure and checked it against historical evidence.

## Independent research-integrity checks

Blocks 1–3: 151/151 deliberately invalid cases rejected.

Block 4: 56/56 additional closure corruptions rejected.

Day 17 total: 207/207 integrity negative-test cases.

Twelve historical source fingerprints matched.

The negative tests are checks of research artifacts,
not robot trials, model-performance measurements,
or proof of causal reasoning-action faithfulness.

## Established capabilities

A provisional five-field annotation format can be
validated structurally.

Previously archived LIBERO-Spatial observations and
static task definitions support a scoped feasibility
assessment.

A synthetic provenance-aware grouping procedure can
keep declared related records together in a
deterministic illustrative partition.

## Outstanding requirements

No verified expert-demonstration dataset has been
established in the inspected source locations.

No real reasoning labels have been accepted.

No genuine demonstration trajectories were split.

No new pretrained inference, adapter optimization,
or simulator rollout occurred during Day 17.

Task success and learned reasoning-action faithfulness
improvements were not established.

All seven training-readiness gates remain UNVERIFIED.

## Priority for the next research phase

Locate and validate genuine LIBERO expert
demonstrations and their episode/action structure,
then validate field semantics and annotation review.

Only after real provenance is known should the
trajectory-grouping protocol be applied and audited.

The original UESTC midterm Word form remains
unchanged and was not submitted.

**Block 4:** Independently verified; final Git
checkpoint pending at documentation time.
"""

write_once(NOTE, note)

# --------------------------------------------------
# 5. Close Day 17 daily research record.
# --------------------------------------------------

original_daily = git(
    "show", "HEAD:" + DAILY
).decode("utf-8")

old_status = (
    "**Block 3 status:** Independently verified;\n"
    "Git checkpoint pending."
)

new_status = (
    "**Block 3 status:** Independently verified and\n"
    "committed as `9d2006e`."
)

require(
    original_daily.count(old_status) == 1,
    "Original Block 3 status differs",
)

daily_base = original_daily.replace(
    old_status, new_status
)

old_remaining = """## Remaining Scheduled Research Blocks

Block 4: Consolidated Day 17 independent
verification, research documentation, and
final Git checkpoint.

Block 4 remains pending.
"""

require(
    daily_base.endswith(old_remaining),
    "Unexpected original Day 17 ending",
)

closure_section = """## Block 4 — Consolidated Research Closure

**Actual execution:** October 5, 2026.

Generated a supervisor-readable Day 17 closure
summary and a fingerprinted evidence manifest.

Independently verified the closure against twelve
historical research-source fingerprints.

Recounted 151 earlier negative-test rejections
directly from their independent verification logs.

The Block 4 independent verifier rejected all
56 additional corrupted cases.

Across Blocks 1–4, 207/207 deliberate integrity
negative-test cases were rejected.

These are methodological and provenance checks,
not manipulation trials or model success metrics.

No validated real LIBERO expert demonstrations,
accepted real reasoning labels, or real trajectory
data partitions were established.

The five-field representation `(q, e, rho, u, g)`
remains intact, with gripper intention inside `u`.

All seven training-readiness gates remain unverified.

No new pretrained model inference, adapter
optimization, or simulator action was performed.

The original UESTC university form is unchanged.

**Block 4 status:** Independently verified;
final Git checkpoint pending.

## Day 17 Closure and Next Research Priorities

The scheduled October 2 methodological and
documentation research work was completed during
the October 5 catch-up.

Next priorities are obtaining verified expert
demonstration episodes, validating reasoning-field
semantics and annotations, auditing real
trajectory-level data splits, and establishing
the native adapter training pathway.

No claims of completed real adapter training,
task success, or improved causal
reasoning-action faithfulness are made.
"""

expected_daily = (
    daily_base[:-len(old_remaining)]
    + closure_section
)

update_once(
    DAILY,
    original_daily,
    expected_daily,
)

# --------------------------------------------------
# 6. Append final Paper 1 claim-evidence entry.
# --------------------------------------------------

original_ledger = git(
    "show", "HEAD:" + LEDGER
).decode("utf-8")

require(
    LEDGER_HEADING not in original_ledger,
    "Block 4 ledger entry already committed",
)

ledger_entry = f"""{LEDGER_HEADING}

**Scheduled research date:** October 2, 2026.

**Actual catch-up execution:** October 5, 2026.

**Supported claim:** Day 17's annotation-contract,
LIBERO-feasibility and synthetic-splitting work was
consolidated into an independently checked research
closure.

**Supervisor-readable report:** `{REPORT}`

**Closure manifest:** `{MANIFEST}`

**Independent verification:** `{VERIFY_LOG}`

**Evidence:** Twelve historical source fingerprints;
151/151 previous recorded negative-test rejections;
56/56 additional closure negative-test rejections;
207/207 cumulative Day 17 integrity checks.

**Interpretation:** Research methods, provenance
and documentation were checked. These are not
robot trials or evidence of improved policy results.

**Limitations:** No verified real expert episodes,
accepted real reasoning labels, validated
real-data splits, or task-success results.

**Readiness:** G1–G7 remain unverified.

**Experimental activity:** Zero additional model
inference, training steps or simulator actions.

**Original university form:** Unchanged.
"""

expected_ledger = (
    original_ledger.rstrip("\n")
    + "\n\n"
    + ledger_entry.strip()
    + "\n"
)

update_once(
    LEDGER,
    original_ledger,
    expected_ledger,
)

# --------------------------------------------------
# 7. Final preservation and idempotence checks.
# --------------------------------------------------

require(
    read(DAILY).count(
        "## Block 4 — Consolidated Research Closure"
    ) == 1,
    "Duplicate Block 4 daily report",
)

require(
    read(LEDGER).count(LEDGER_HEADING) == 1,
    "Duplicate Block 4 claim-evidence entry",
)

for path, digest in sources.items():
    require(
        sha(path) == digest,
        "Protected historical evidence changed: "
        + path,
    )

require(
    sha(REPORT) == manifest["closure_report_sha256"],
    "Supervisor-readable report changed",
)

require(
    sha(form) == closure16["original_form_sha256"],
    "University Word form changed",
)

print()
print("PASS: Block 4 interpretation note created")
print("PASS: Block 3 committed status reconciled")
print("PASS: Day 17 daily report closed once")
print("PASS: Paper 1 claim-evidence ledger updated once")
print("PASS: closure report and manifest preserved")
print("PASS: 207 negative integrity tests correctly recorded")
print("PASS: all seven readiness gates unverified")
print("PASS: original university Word form unchanged")
print("PASS: zero inference, training or simulation")
print("DAY 17 BLOCK 4 DOCUMENTATION: PASS")
