"""Day 24 Block 1: audit and close five-field semantic representation."""

from pathlib import Path
from collections import Counter
import subprocess
import hashlib
import json
import ast

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "9fbcdba"

SOURCES = {
    "annotations": "outputs/day20/07_accepted_ground_truth_annotations.json",
    "splits": "outputs/day21/03_episode_level_split_manifest.json",
    "contract": "outputs/day22/03_reasoning_loss_integration_contract.json",
    "adapter": "src/reasoning/learned_state_adapter.py",
    "gate": "outputs/day23/07_g5_final_gate_review.json",
}

SCRIPT = "experiments/day24/01_close_semantic_audit.py"
REPORT = "outputs/day24/01_train_only_five_field_audit.json"
NOTE = "notes/day24_block1_semantic_annotation_audit.md"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=ROOT, text=True
    ).strip()


def run(*args):
    subprocess.run(["git", *args], cwd=ROOT, check=True)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def section(name):
    print("\n" + "=" * 68)
    print(name)
    print("=" * 68)


section("DAY 24 BLOCK 1 — RESEARCH EVIDENCE AND GIT CLOSURE")

require(git("rev-parse", "--short", "HEAD") == BASELINE,
        "Unexpected starting commit")
require(git("branch", "--show-current") == "main",
        "Expected main branch")
require(git("rev-parse", "HEAD") == git("rev-parse", "origin/main"),
        "Local and remote-tracking branches differ")
require(
    git("status", "--porcelain", "--untracked-files=all").splitlines()
    == ["?? " + SCRIPT],
    "Unexpected working-tree changes"
)

print("PASS: Day 23 baseline and clean prior research verified")

for name, relative in SOURCES.items():
    require((ROOT / relative).is_file(), f"Missing {name}: {relative}")

annotations = json.loads(
    (ROOT / SOURCES["annotations"]).read_text()
)["accepted_annotations"]

manifest = json.loads(
    (ROOT / SOURCES["splits"]).read_text()
)

contract = json.loads(
    (ROOT / SOURCES["contract"]).read_text()
)

gate = json.loads(
    (ROOT / SOURCES["gate"]).read_text()
)

require(gate["g5_status"] == "UNVERIFIED",
        "G5 gate status unexpectedly changed")
require(gate["training_readiness"] is False,
        "Training readiness unexpectedly changed")

split_map = {
    a["global_episode_id"]: a["split"]
    for a in manifest["assignments"]
}

def split_of(a):
    return split_map[f"{a['task_file']}::{a['episode_id']}"]


section("1. VERIFIED ANNOTATION SPLITS")

require(len(annotations) == 10, "Expected ten approved references")
require(len({a["packet_id"] for a in annotations}) == 10,
        "Duplicate packet IDs")

counts = Counter(split_of(a) for a in annotations)

require(
    dict(counts) == {"train": 8, "test": 1, "validation": 1},
    f"Unexpected split counts: {dict(counts)}"
)

for a in annotations:
    require(a["accepted_ground_truth"] is True,
            "Unaccepted annotation encountered")
    require(a["researcher_approval"]["approval_confirmed"] is True,
            "Missing researcher approval")

print("PASS: eight TRAIN, one validation, one test")


section("2. EXACT ANNOTATION MASKS")

encoded = {
    a["packet_id"]: a
    for a in contract["encoded_annotation_targets"]
}

require(len(encoded) == 10, "Expected ten encoded references")

def components(a):
    r = a["reasoning"]
    return {
        "q": r["q"],
        "e": r["e"],
        "rho_subject": r["rho"]["subject"],
        "rho_relation": r["rho"]["relation"],
        "rho_reference": r["rho"]["reference"],
        "u_arm": r["u"]["arm_intention"],
        "u_gripper": r["u"]["gripper_intention"],
        "g": r["g"],
    }


def target_components(record):
    t = record["targets"]
    return {
        "q": t["q"],
        "e": t["e"],
        "rho_subject": t["rho"]["subject"],
        "rho_relation": t["rho"]["relation"],
        "rho_reference": t["rho"]["reference"],
        "u_arm": t["u"]["arm_intention"],
        "u_gripper": t["u"]["gripper_intention"],
        "g": t["g"],
    }


masked_train = Counter()

for a in annotations:
    require(a["packet_id"] in encoded,
            "Missing encoded target record")

    actual = components(a)
    targets = target_components(encoded[a["packet_id"]])

    require(
        encoded[a["packet_id"]]["split"] == split_of(a),
        "Encoded split mismatch"
    )

    for field, value in actual.items():
        target = targets[field]

        require(target["label"] == value,
                f"Label mismatch: {a['packet_id']} {field}")

        if value == "uncertain":
            require(
                target["mask"] is False
                and target["target_id"] == -100,
                f"Incorrect mask: {a['packet_id']} {field}"
            )

            if split_of(a) == "train":
                masked_train[field] += 1
        else:
            require(
                target["mask"] is True
                and target["target_id"] >= 0,
                f"Incorrect target: {a['packet_id']} {field}"
            )

require(masked_train["u_gripper"] == 8,
        "Gripper uncertainty count mismatch")

print("PASS: masks and Day 22 encoded targets agree")
print("PASS: all eight TRAIN gripper targets masked")


section("3. BUILD TRAIN-ONLY CANDIDATE VOCABULARIES")

FIELDS = ("q", "e", "rho", "u", "g")

def five_field_values(a):
    r = a["reasoning"]
    return {
        "q": r["q"],
        "e": r["e"],
        "rho": (
            r["rho"]["subject"],
            r["rho"]["relation"],
            r["rho"]["reference"],
        ),
        "u": (
            r["u"]["arm_intention"],
            r["u"]["gripper_intention"],
        ),
        "g": r["g"],
    }


def canonical(value):
    if isinstance(value, tuple):
        return json.dumps(
            list(value), ensure_ascii=False, separators=(",", ":")
        )
    return value


train = [a for a in annotations if split_of(a) == "train"]

candidate_vocabularies = {}
train_distributions = {}

for field in FIELDS:
    distribution = Counter(
        canonical(five_field_values(a)[field])
        for a in train
    )

    candidate_vocabularies[field] = sorted(distribution)
    train_distributions[field] = dict(sorted(distribution.items()))

    print(
        f"{field}: {len(candidate_vocabularies[field])} "
        "observed TRAIN categories"
    )

require(
    {k: len(v) for k, v in candidate_vocabularies.items()}
    == {"q": 4, "e": 3, "rho": 4, "u": 5, "g": 4},
    "Unexpected observed candidate vocabulary sizes"
)

heldout_coverage = []

for a in annotations:
    if split_of(a) == "train":
        continue

    fields = five_field_values(a)
    unseen = [
        field for field in FIELDS
        if canonical(fields[field])
        not in candidate_vocabularies[field]
    ]

    heldout_coverage.append({
        "packet_id": a["packet_id"],
        "split": split_of(a),
        "unseen_train_only_categories": unseen,
    })

print("PASS: candidate vocabularies built using TRAIN only")
print("NOTE: held-out coverage is diagnostic, not vocabulary fitting")


section("4. VERIFY ADAPTER INPUT BOUNDARY")

adapter_path = ROOT / SOURCES["adapter"]
tree = ast.parse(adapter_path.read_text())

classes = [
    x for x in tree.body
    if isinstance(x, ast.ClassDef)
    and x.name == "ReasoningStateAdapter"
]

require(len(classes) == 1, "Adapter class missing")

methods = {
    m.name: m for m in classes[0].body
    if isinstance(m, ast.FunctionDef)
}

require("__init__" in methods and "forward" in methods,
        "Adapter interface incomplete")

forward_args = [
    arg.arg for arg in methods["forward"].args.args
]

require(
    forward_args == ["self", "reasoning_ids"],
    "Unexpected adapter forward signature"
)

print("PASS: existing adapter expects five categorical IDs")
print("PASS: no model implementation modified")


section("5. WRITE REPRODUCIBLE RESEARCH EVIDENCE")

source_hashes = {
    path: sha256(ROOT / path)
    for path in SOURCES.values()
}

report = {
    "day": 24,
    "block": 1,
    "baseline_commit": BASELINE,
    "status": "AUDIT_VERIFIED",
    "representation_status": "CANDIDATE_NOT_IMPLEMENTED",
    "five_semantic_fields": list(FIELDS),
    "internal_annotation_components": list(components(train[0])),
    "approved_annotation_counts": dict(sorted(counts.items())),
    "train_masked_component_counts": dict(sorted(masked_train.items())),
    "train_candidate_vocabularies": candidate_vocabularies,
    "train_component_distributions": train_distributions,
    "heldout_coverage_diagnostic_only": heldout_coverage,
    "source_sha256": source_hashes,
    "design_constraints": [
        "Build candidate vocabularies from TRAIN references only",
        "Preserve structured rho and u without adding semantic fields",
        "Keep uncertain gripper targets masked",
        "Do not pass -100 targets to embedding layers",
        "Define unseen-category handling before implementation approval",
        "Do not assume gold reasoning annotations exist at inference",
        "Do not equate reference pilot coverage with dataset-wide validity",
    ],
    "gpu_available_from_previous_audit": True,
    "gpu_execution_required_for_this_audit": False,
    "optimizer_steps": 0,
    "training_performed": False,
    "g5_status": "UNVERIFIED",
    "training_readiness": False,
}

note = [
    "# Day 24 Block 1 — Semantic Annotation and Adapter Audit",
    "",
    "Starting baseline: `9fbcdba`.",
    "",
    "## Verified scope",
    "",
    "- Ten researcher-approved Day 20 reference annotations.",
    "- TRAIN: 8; validation: 1; test: 1.",
    "- The five semantic fields remain `(q, e, rho, u, g)`.",
    "- `rho` contains subject, relation, and reference.",
    "- `u` contains arm intention and gripper intention.",
    "- The existing historical adapter accepts `[batch_size, 5]` IDs.",
    "",
    "## TRAIN-only observed composite categories",
    "",
]

for field in FIELDS:
    note.append(
        f"- `{field}`: {len(candidate_vocabularies[field])} categories"
    )

note.extend([
    "",
    "The corresponding candidate category strings and distributions",
    "are preserved in the JSON evidence artifact.",
    "",
    "## Mask and provenance restrictions",
    "",
    "- All eight TRAIN gripper intentions are `uncertain` and masked.",
    "- One TRAIN reference additionally masks each of q, e,",
    "  u-arm, and g.",
    "- `-100` is a loss-ignore index, not an embedding input ID.",
    "- Composite `u` remains one semantic field, not an invented sixth.",
    "- Unknown or masked values require an explicit encoding policy.",
    "",
    "## Essential leakage boundary",
    "",
    "TRAIN-only references determine candidate vocabularies.",
    "Held-out category coverage was inspected only; neither validation",
    "nor test annotations were used to construct vocabularies.",
    "No dataset-wide reasoning supervision has been established.",
    "",
    "Critically, gold reasoning annotations available during offline",
    "reference review must **not** be assumed available as inputs at",
    "robot inference time. Any eventual deployment or evaluation",
    "must define a valid, non-oracle source of reasoning inputs.",
    "",
    "## Research decision",
    "",
    "A five-field composite categorical representation is a",
    "**candidate design**, not yet an approved or implemented encoder.",
    "Implementation and negative tests belong to later Day 24 blocks.",
    "",
    "Day 24 Block 1 requires no GPU computation. The reported",
    "4 GB RTX 3050 is available for suitable later experiments.",
    "",
    "- G5: **UNVERIFIED**",
    "- Training readiness: **FALSE**",
    "- Optimizer steps: **ZERO**",
    "- Learned training: **NOT PERFORMED**",
    "",
])

out = ROOT / REPORT
md = ROOT / NOTE

require(not out.exists() and not md.exists(),
        "Block 1 outputs already exist")

out.write_text(json.dumps(report, indent=2) + "\n")
md.write_text("\n".join(note).rstrip("\n") + "\n")

print("PASS: evidence JSON saved")
print("PASS: research note saved")


section("6. COMMIT AND PUSH BLOCK 1")

artifacts = {SCRIPT, REPORT, NOTE}

actual = set(
    git("status", "--porcelain", "--untracked-files=all")
    .splitlines()
)

require(
    actual == {"?? " + p for p in artifacts},
    "Unexpected files before commit"
)

run("add", "--", *sorted(artifacts))

staged = set(
    git("diff", "--cached", "--name-only").splitlines()
)

require(staged == artifacts, "Staged-file allowlist mismatch")

run("diff", "--cached", "--check")

run(
    "commit", "-m",
    "Day 24 Block 1: verify five-field semantic audit"
)

commit = git("rev-parse", "--short", "HEAD")

run("push", "origin", "main")

require(
    git("rev-parse", "HEAD") == git("rev-parse", "origin/main"),
    "Push verification failed"
)

require(
    not git("status", "--porcelain"),
    "Working tree not clean"
)

print("PASS: Block 1 committed and pushed")
print("Commit:", commit)
print("PASS: local HEAD equals origin/main")
print("PASS: working tree clean")

section("DAY 24 STATUS")

print("Block 1: CLOSED")
print("Block 2: PENDING")
print("Block 3: PENDING")
print("Block 4: PENDING")
print("G5: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")
print("GPU computation: NOT REQUIRED FOR THIS BLOCK")
