"""
Day 17 Block 1 — Research documentation.

Scheduled: October 2, 2026
Actual catch-up: October 5, 2026

Document independently verified annotation-contract work.
No inference, model training, or simulator execution.
"""

import hashlib
import json
import subprocess
from pathlib import Path

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[2]

MANIFEST = Path(
    "outputs/day17/01_annotation_contract_manifest.json"
)

GENERATION_LOG = Path(
    "outputs/day17/01_annotation_contract_generation.txt"
)

VERIFICATION_LOG = Path(
    "outputs/day17/02_annotation_contract_verification.txt"
)

NOTE = Path(
    "notes/day17_block1_annotation_interpretation.md"
)

DAILY = Path(
    "reports/daily/2026-10-02_catchup.md"
)

LEDGER = Path(
    "notes/paper1/claim_evidence_ledger.md"
)

LEDGER_HEADING = (
    "## Day 17 Block 1 — Verified Annotation Contract"
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def git(*args):
    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
    )


def text_file(path):
    return (ROOT / path).read_text(encoding="utf-8")


def sha(path):
    return hashlib.sha256(
        (ROOT / path).read_bytes()
    ).hexdigest()


def load(path):
    return json.loads(text_file(path))


def write_once(path, content):
    full_path = ROOT / path
    full_path.parent.mkdir(parents=True, exist_ok=True)

    if full_path.exists():
        require(
            text_file(path) == content,
            f"Existing document differs: {path}",
        )
        print("Already correct:", path)
    else:
        full_path.write_text(
            content,
            encoding="utf-8",
        )
        print("Created:", path)


print("=" * 72)
print("DAY 17 BLOCK 1 — RESEARCH DOCUMENTATION")
print("=" * 72)

# --------------------------------------------------
# 1. Verify the repository checkpoint.
# --------------------------------------------------

require(
    git("branch", "--show-current")
    .decode().strip() == "main",
    "Unexpected Git branch",
)

require(
    git("rev-parse", "--short", "HEAD")
    .decode().strip() == "8fe37d0",
    "Incorrect starting checkpoint",
)

require(
    git("rev-parse", "--short", "origin/main")
    .decode().strip() == "8fe37d0",
    "Remote-tracking checkpoint differs",
)

require(
    subprocess.run(
        ["git", "diff", "--cached", "--quiet"],
        cwd=ROOT,
    ).returncode == 0,
    "Files are already staged",
)

allowed = {
    "?? examples/day17/synthetic_annotation_fixture_v1.json",
    "?? experiments/day17/01_generate_annotation_contract.py",
    "?? experiments/day17/02_verify_annotation_contract.py",
    "?? experiments/day17/03_document_annotation_contract.py",
    "?? notes/day17_block1_annotation_guidelines.md",
    "?? notes/day17_block1_annotation_interpretation.md",
    "?? outputs/day17/01_annotation_contract_generation.txt",
    "?? outputs/day17/01_annotation_contract_manifest.json",
    "?? outputs/day17/02_annotation_contract_verification.txt",
    "?? outputs/day17/03_annotation_contract_documentation.txt",
    "?? reports/daily/2026-10-02_catchup.md",
    "?? schemas/reasoning/day17_annotation_v1.schema.json",
    " M notes/paper1/claim_evidence_ledger.md",
}

changes = {
    x.decode()
    for x in git(
        "status",
        "--porcelain=v1",
        "--untracked-files=all",
        "-z",
    ).split(b"\0")
    if x
}

require(
    changes <= allowed,
    "Unexpected working-tree changes: "
    + repr(sorted(changes - allowed)),
)

print("PASS: correct Day 16 starting checkpoint")
print("PASS: only expected Day 17 files present")

# --------------------------------------------------
# 2. Recheck source and deliverable fingerprints.
# --------------------------------------------------

manifest = load(MANIFEST)

require(
    manifest["schema_version"]
    == "day17_block1_contract_manifest_v1",
    "Incorrect contract manifest",
)

require(
    manifest["scheduled_research_date"]
    == "2026-10-02",
    "Incorrect scheduled research date",
)

require(
    manifest["actual_preparation_date"]
    == "2026-10-05",
    "Incorrect catch-up date",
)

require(
    manifest["starting_commit"]
    == "8fe37d0",
    "Incorrect source checkpoint",
)

sources = manifest["source_file_sha256"]

require(
    len(sources) == 6,
    "Unexpected number of source files",
)

for relative, expected in sources.items():
    require(
        sha(Path(relative)) == expected,
        "Source fingerprint mismatch: " + relative,
    )

for name, hash_name in (
    ("schema_path", "schema_sha256"),
    ("fixture_path", "fixture_sha256"),
    ("guidelines_path", "guidelines_sha256"),
):
    path = Path(manifest[name])

    require(
        sha(path) == manifest[hash_name],
        "Deliverable fingerprint mismatch: " + name,
    )

schema = load(Path(manifest["schema_path"]))
fixture = load(Path(manifest["fixture_path"]))

Draft202012Validator.check_schema(schema)
Draft202012Validator(schema).validate(fixture)

require(
    list(fixture["reasoning"])
    == ["q", "e", "rho", "u", "g"],
    "Five-field order changed",
)

require(
    "gripper_intention"
    in fixture["reasoning"]["u"],
    "Gripper intention missing from u",
)

require(
    manifest["vocabulary_status"]
    == "proposed_unreviewed",
    "Vocabulary review claimed prematurely",
)

require(
    manifest["fixture_is_synthetic"] is True,
    "Synthetic example misrepresented",
)

require(
    manifest["real_annotations_accepted"] == 0
    and manifest["real_annotations_reviewed"] == 0,
    "Unsupported real-annotation claim",
)

require(
    manifest["independent_verification_completed"]
    is False,
    "Generation-stage manifest was modified",
)

print("PASS: six research-source fingerprints")
print("PASS: schema, fixture and guideline fingerprints")
print("PASS: JSON Schema Draft 2020-12")

# --------------------------------------------------
# 3. Confirm independently verified results.
# --------------------------------------------------

generation = text_file(GENERATION_LOG)
verification = text_file(VERIFICATION_LOG)

require(
    "DAY 17 BLOCK 1 CONTRACT GENERATION: PASS"
    in generation,
    "Generator did not complete",
)

require(
    "DAY 17 BLOCK 1 INDEPENDENT VERIFICATION: PASS"
    in verification,
    "Independent verifier did not complete",
)

require(
    "Negative tests: 53/53 PASS"
    in verification,
    "Negative tests incomplete",
)

require(
    "Additional positive synthetic cases: 4/4 PASS"
    in verification,
    "Positive synthetic tests incomplete",
)

require(
    "Standards-level JSON Schema: PASS"
    in verification,
    "Standards validation missing",
)

gates = manifest["training_readiness_gates"]

require(
    len(gates) == 7
    and all(
        value == "unverified"
        for value in gates.values()
    ),
    "Training-readiness status changed",
)

for key in (
    "additional_model_inferences",
    "additional_adapter_training_steps",
    "additional_simulator_actions",
):
    require(
        type(manifest[key]) is int
        and manifest[key] == 0,
        "Unexpected research activity: " + key,
    )

print("PASS: independent negative tests 53/53")
print("PASS: five valid synthetic examples")
print("PASS: all seven training gates unverified")

# --------------------------------------------------
# 4. Protect original UESTC Word form.
# --------------------------------------------------

closure = load(Path(
    "outputs/day16/10_catchup_closure_manifest.json"
))

original_form = Path(closure["original_form_path"])

require(
    sha(original_form)
    == closure["original_form_sha256"],
    "Original university form changed",
)

require(
    subprocess.run(
        [
            "git", "check-ignore", "-q",
            "--", str(original_form)
        ],
        cwd=ROOT,
    ).returncode == 0,
    "Original university form not ignored",
)

print("PASS: original UESTC form unchanged")

# --------------------------------------------------
# 5. Research interpretation.
# --------------------------------------------------

note = """# Day 17 Block 1 — Annotation Contract Interpretation

**Scheduled research date:** October 2, 2026.

**Actual catch-up preparation:** October 5, 2026.

**Starting Git checkpoint:** `8fe37d0`.

## Objective

Define a reproducible proposed annotation contract for
the five-field reasoning representation used in the
MSc Vision–Language–Action research.

## Implemented research artifacts

- Draft 2020-12 JSON Schema.
- Versioned five-field vocabulary.
- Explicitly artificial annotation fixture.
- Annotation and provenance guidelines.
- Source-fingerprint manifest.
- Independent structural and integrity verifier.

The representation is:

`r_t = (q_t, e_t, rho_t, u_t, g_t)`.

Gripper intention is part of `u_t`. There is no
additional sixth reasoning field.

## Verification results

The contract passed standards-level JSON Schema
validation.

The original fixture and four additional synthetic
positive cases passed.

Fifty-three of fifty-three deliberate negative
cases were rejected by the independent verifier.

Six of six research-source fingerprints matched.

The verifier tested selected structural,
referential, temporal, provenance, and
motion/gripper consistency requirements.

## Scientific interpretation

A valid annotation record does not necessarily
describe the visual scene or intended action
correctly.

No real LIBERO observation has been semantically
annotated or independently adjudicated in this block.

The current vocabulary is provisional.

Spatial relations require an explicitly established
reference frame and an annotation review procedure.

The v1 validator deliberately refuses records
claiming accepted annotations because external
review and adjudication have not been implemented.

## Readiness status

G1 field semantics: UNVERIFIED.

G2 ground-truth annotations: UNVERIFIED.

G3 leakage-safe splits: UNVERIFIED.

G4 native training loss: UNVERIFIED.

G5 parameter isolation: UNVERIFIED.

G6 controls and metrics: UNVERIFIED.

G7 compute and safety: UNVERIFIED.

## Experimental scope

Additional model inferences: 0.

Additional adapter training steps: 0.

Additional simulator actions: 0.

Original UESTC Word form: unchanged.

**Block 1 status:** Independently verified;
final Git checkpoint pending.
"""

daily = """# Day 17 — October 2, 2026 Research Catch-up

**Actual execution date:** October 5, 2026.

**Thesis:** Improving Causal Reasoning–Action
Faithfulness in Vision–Language–Action Models
for Robotic Manipulation.

**Starting checkpoint:** `8fe37d0`.

## Block 1 — Reasoning Annotation Contract

Developed a proposed five-field annotation contract
for `(q, e, rho, u, g)`.

Created a Draft 2020-12 JSON Schema, an explicitly
synthetic fixture, versioned annotation guidelines,
and a source-fingerprint manifest.

Gripper intention remains within `u`.

Independent verification passed:

- Five valid synthetic annotation examples.
- Fifty-three rejected negative-test cases.
- Six matched research-source fingerprints.
- Standards-level JSON Schema validation.

The tests provide structural and provenance
safeguards, not evidence that real annotation
values are semantically correct.

No real LIBERO annotations were reviewed or accepted.

All seven training-readiness gates remain unverified.

No pretrained inference, adapter training, or
simulator actions occurred during this block.

The original UESTC Word form remains unchanged.

**Block 1:** Independently verified; Git
checkpoint pending.

## Remaining Scheduled Research Blocks

Block 2: LIBERO dataset and annotation feasibility.

Block 3: Trajectory-level leakage-safe split design.

Block 4: Consolidated research verification,
daily documentation, and final checkpoint.

These blocks are planned, not completed.
"""

ledger_section = f"""{LEDGER_HEADING}

**Scheduled research date:** October 2, 2026.

**Actual work date:** October 5, 2026.

**Claim:** A proposed five-field reasoning
annotation contract was implemented and passed
structural, standards-level, and research-integrity
verification.

**Schema:**
`schemas/reasoning/day17_annotation_v1.schema.json`

**Guidelines:**
`notes/day17_block1_annotation_guidelines.md`

**Manifest:**
`outputs/day17/01_annotation_contract_manifest.json`

**Independent verification:**
`outputs/day17/02_annotation_contract_verification.txt`

**Evidence:** Five valid synthetic examples,
53/53 rejected negative cases, and 6/6 matching
research-source fingerprints.

**Interpretation:** These results verify the
annotation format and selected consistency rules,
not actual reasoning correctness for LIBERO.

**Outstanding:** Expert-reviewed field semantics,
real grounded annotations, agreement studies,
trajectory-safe splits, and pretrained-model
training integration.

**Readiness:** All seven gates remain unverified.

**Experimental execution:** No additional model
inferences, training steps, or simulator actions.
"""

# Create the new research documents.
write_once(NOTE, note)
write_once(DAILY, daily)

# Append to the existing Paper 1 ledger once.
ledger_path = str(LEDGER)

original_ledger = git(
    "show", "HEAD:" + ledger_path
).decode("utf-8")

require(
    LEDGER_HEADING not in original_ledger,
    "Block 1 ledger section already committed",
)

expected_ledger = (
    original_ledger.rstrip("\n")
    + "\n\n"
    + ledger_section.strip()
    + "\n"
)

current_ledger = text_file(LEDGER)

if current_ledger == original_ledger:
    (ROOT / LEDGER).write_text(
        expected_ledger,
        encoding="utf-8",
    )
    print("Updated:", LEDGER)

else:
    require(
        current_ledger == expected_ledger,
        "Unexpected ledger modifications",
    )
    print("Already recorded:", LEDGER)

require(
    text_file(LEDGER).count(LEDGER_HEADING) == 1,
    "Duplicate ledger entry",
)

# Final preservation check.
for path, expected in sources.items():
    require(
        sha(Path(path)) == expected,
        "Research source changed: " + path,
    )

require(
    sha(original_form)
    == closure["original_form_sha256"],
    "University form changed",
)

print()
print("PASS: interpretation note documented")
print("PASS: Day 17 daily report created")
print("PASS: claim-evidence ledger updated once")
print("PASS: source and original-form preservation")
print("PASS: no inference, training, or simulation")
print("DAY 17 BLOCK 1 DOCUMENTATION: PASS")
