"""
Day 16 Block 3 — Independent adapter-protocol verification.

Rechecks committed evidence, archived inference counts,
protocol safeguards, provenance and in-memory corruption tests.

No model inference, training or simulator execution.
"""

import ast
import copy
import hashlib
import json
import re
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

PROTOCOL = ROOT / "notes/day16_block3_adapter_training_protocol.md"
MANIFEST = ROOT / (
    "outputs/day16/07_adapter_training_protocol_manifest.json"
)

EXPECTED_SOURCES = {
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
}

EXPECTED_COUNTS = {
    "original_baseline": 2,
    "zero_adapter": 3,
    "fixed_probe": 6,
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

EXPECTED_HEADINGS = (
    "## 1. Research objective and hypothesis",
    "## 2. Verified implementation starting point",
    "## 3. Reasoning-state representation",
    "## 4. Annotation schema and provenance",
    "## 5. Dataset preparation and leakage prevention",
    "## 6. Model and frozen-backbone contract",
    "## 7. Candidate optimization procedure",
    "## 8. Baselines and negative controls",
    "## 9. Evaluation metrics and inference scope",
    "## 10. Reproducibility and experiment registry",
    "## 11. Required readiness gates",
    "## 12. Status and outstanding decisions",
    "## 13. Source evidence",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def git(*args):
    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
    )


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def sha_file(path):
    return sha_bytes(path.read_bytes())


def sha_text(value):
    return sha_bytes(value.encode("utf-8"))


def load(relative):
    return json.loads(
        (ROOT / relative).read_text(encoding="utf-8")
    )


def normalized(value):
    return " ".join(value.split())


print("=" * 76)
print("DAY 16 BLOCK 3 — INDEPENDENT TRAINING PROTOCOL REVIEW")
print("=" * 76)

# ---------------------------------------------------
# 1. Verify starting checkpoint and historical data.
# ---------------------------------------------------

require(
    git("branch", "--show-current").decode().strip() == "main",
    "Incorrect repository branch",
)

require(
    git("rev-parse", "--short", "HEAD").decode().strip()
    == "d11b139",
    "Unexpected starting checkpoint",
)

require(
    git("rev-parse", "--short", "origin/main").decode().strip()
    == "d11b139",
    "Remote checkpoint does not match",
)

for name, count in (
    ("outputs/day15/04_methodology_source_manifest.json", 17),
    ("outputs/day15/07_results_source_manifest.json", 12),
    ("outputs/day15/10_consolidation_manifest.json", 8),
    ("outputs/day16/04_midterm_sections_manifest.json", 6),
):
    data = load(name)
    sources = data["source_file_sha256"]

    require(len(sources) == count, "Historical manifest count")

    for path, expected in sources.items():
        require(
            sha_file(ROOT / path) == expected,
            "Historical fingerprint mismatch: " + path,
        )

    print(f"PASS: historical evidence fingerprints {count}/{count}")

# Independently reconstruct experiment counts.

experiment_paths = {
    "original_baseline":
        "outputs/day14/01_real_checkpoint_baseline.json",
    "zero_adapter":
        "outputs/day14/03_zero_adapter_real_integration.json",
    "fixed_probe":
        "outputs/day14/06_real_fixed_probe_inference.json",
}

observed_counts = {}

for name, path in experiment_paths.items():
    record = load(path)

    count = record["model_inferences"]

    require(
        type(count) is int
        and len(record["records"]) == count,
        "Historical inference and record count mismatch",
    )

    require(
        count == EXPECTED_COUNTS[name],
        "Unexpected inference count: " + name,
    )

    require(
        record["adapter_training_steps"] == 0
        and record["simulator_actions"] == 0,
        "Unexpected archived training or simulation",
    )

    require(
        sha_file(ROOT / path)
        == sha_bytes(git("show", "HEAD:" + path)),
        "Historical JSON differs from committed evidence",
    )

    observed_counts[name] = count

require(sum(observed_counts.values()) == 11,
        "Incorrect combined historical inference count")

# Verify actual implementation symbols without executing it.

adapter_tree = ast.parse(
    (
        ROOT / "src/reasoning/learned_state_adapter.py"
    ).read_text(encoding="utf-8")
)

probe_tree = ast.parse(
    (
        ROOT / "src/reasoning/fixed_probe_adapter.py"
    ).read_text(encoding="utf-8")
)

classes = {
    node.name for node in adapter_tree.body
    if isinstance(node, ast.ClassDef)
}

functions = {
    node.name for node in adapter_tree.body
    if isinstance(node, ast.FunctionDef)
}

probe_functions = {
    node.name for node in probe_tree.body
    if isinstance(node, ast.FunctionDef)
}

require(
    "ReasoningStateAdapter" in classes
    and "inject_reasoning_at_state_projection" in functions
    and "make_fixed_probe_adapter" in probe_functions,
    "Expected implementation interface missing",
)

toy = (
    ROOT / "experiments/day13/03_test_learned_reasoning_adapter.py"
).read_text(encoding="utf-8")

require(
    "AdamW(" in toy
    and "mse_loss(" in toy
    and "requires_grad_(False)" in toy,
    "Historical toy-training implementation changed",
)

# Protect the original administrative document.

midterm = load(
    "outputs/day16/04_midterm_sections_manifest.json"
)

form = ROOT / midterm["original_form_path"]

require(
    sha_file(form) == midterm["original_form_sha256"],
    "Original university form changed",
)

require(
    subprocess.run(
        [
            "git", "check-ignore", "-q", "--",
            midterm["original_form_path"],
        ],
        cwd=ROOT,
    ).returncode == 0,
    "Original university form is not ignored",
)

# ---------------------------------------------------
# 2. Define a validator independent of the generator.
# ---------------------------------------------------

REQUIRED_TEXT = (
    "r_t = (q_t, e_t, rho_t, u_t, g_t)",
    "Gripper intention is represented within the existing "
    "action-intention field `u_t`; it is not a sixth field.",
    "The fixed synthetic categorical IDs used during the "
    "real-checkpoint probe are diagnostic inputs, not "
    "semantically verified ground-truth labels.",
    "No annotation dataset is declared ready solely because "
    "the repository contains experimental probe IDs.",
    "Annotations must not use future observations, terminal "
    "success labels, or post-action consequences as if they "
    "were available to the acting policy at time t.",
    "Use **episode/trajectory-level separation** as the "
    "minimum splitting unit.",
    "The Day 13 toy MSE loss must **not** be assumed to "
    "be the correct training objective for the real policy.",
    "If the installed policy uses flow matching, training "
    "must connect the conditioning adapter to its verified "
    "native flow-matching loss",
    "Only approved adapter parameters require gradients.",
    "The frozen pretrained parameters receive no updates.",
    "The zero-initialized output preserves the baseline "
    "at initialization under the tested input conditions.",
    "Repeated noise seeds on the same archived state "
    "are not independent tasks.",
    "An increased L2 difference is not by itself "
    "evidence of improved faithfulness.",
    "Do not start real adapter training while any "
    "required gate is unverified.",
    "**Current training readiness:** Not yet established.",
    "No new adapter optimization, pretrained policy model "
    "inference, simulator action, generalization finding, "
    "or benchmark improvement is claimed here.",
    "It does not demonstrate a learned improvement "
    "in causal reasoning–action faithfulness.",
    "eleven in total.",
)

def validate(manifest, text):

    require(
        manifest["schema_version"]
        == "day16_block3_training_protocol_v1",
        "Invalid protocol schema",
    )

    require(
        manifest["scheduled_research_date"] == "2026-10-01"
        and manifest["actual_preparation_date"] == "2026-10-02",
        "Incorrect research chronology",
    )

    require(
        manifest["starting_commit"] == "d11b139",
        "Incorrect evidence checkpoint",
    )

    require(
        manifest["protocol_path"]
        == "notes/day16_block3_adapter_training_protocol.md",
        "Incorrect protocol path",
    )

    require(
        manifest["protocol_sha256"] == sha_text(text),
        "Invalid protocol fingerprint",
    )

    hashes = manifest["source_file_sha256"]

    require(
        set(hashes) == EXPECTED_SOURCES,
        "Incomplete or unexpected source set",
    )

    for path, expected in hashes.items():
        require(
            sha_file(ROOT / path) == expected,
            "Source fingerprint mismatch: " + path,
        )

    require(
        manifest["historical_real_inferences_by_experiment"]
        == observed_counts,
        "Experimental inference breakdown mismatch",
    )

    require(
        type(manifest["historical_real_inferences_total"]) is int
        and manifest["historical_real_inferences_total"]
        == sum(observed_counts.values()),
        "Cumulative inference count mismatch",
    )

    require(
        manifest["field_names"]
        == ["q", "e", "rho", "u", "g"],
        "Invalid reasoning field schema",
    )

    require(
        manifest["gripper_intention_in_u"] is True,
        "Gripper intention displaced outside u",
    )

    require(
        manifest["verified_code_symbols"]
        == {
            "adapter_class": "ReasoningStateAdapter",
            "injection_function":
                "inject_reasoning_at_state_projection",
            "fixed_probe_factory": "make_fixed_probe_adapter",
        },
        "Incorrect verified code interface",
    )

    require(
        manifest["tracked_annotation_like_paths"] == [],
        "Unreviewed annotation inventory mutation",
    )

    gates = manifest["training_readiness_gates"]

    require(
        set(gates) == EXPECTED_GATES,
        "Missing or invented training-readiness gate",
    )

    require(
        all(value == "unverified" for value in gates.values()),
        "Training readiness asserted without evidence",
    )

    require(
        manifest["training_protocol_is_design_only"] is True,
        "Design-only boundary violated",
    )

    for name in (
        "actual_pretrained_policy_training_completed",
        "learned_faithfulness_improvement_demonstrated",
        "heldout_generalization_demonstrated",
        "benchmark_task_success_improvement_demonstrated",
    ):
        require(
            manifest[name] is False,
            "Unsupported research claim: " + name,
        )

    for name in (
        "additional_model_inferences",
        "additional_adapter_training_steps",
        "additional_simulator_actions",
    ):
        require(
            type(manifest[name]) is int
            and manifest[name] == 0,
            "Unverified experimental activity: " + name,
        )

    positions = []

    for heading in EXPECTED_HEADINGS:
        require(
            text.count(heading + "\n") == 1,
            "Missing or repeated section: " + heading,
        )
        positions.append(text.index(heading))

    require(
        positions == sorted(positions),
        "Protocol sections out of order",
    )

    content = normalized(text)

    for phrase in REQUIRED_TEXT:
        require(
            phrase in content,
            "Scientific safeguard missing: " + phrase,
        )

    for number in range(1, 8):
        require(
            f"**Gate G{number}" in text,
            "Training-readiness gate description missing",
        )


manifest = load(
    "outputs/day16/07_adapter_training_protocol_manifest.json"
)

document = PROTOCOL.read_text(encoding="utf-8")

validate(manifest, document)

print("PASS: 13/13 research-source fingerprints")
print("PASS: Day 14 independent counts 2 + 3 + 6 = 11")
print("PASS: five reasoning fields and correct gripper placement")
print("PASS: seven unverified training-readiness gates")
print("PASS: native training-loss and backbone-freezing safeguards")
print("PASS: annotations, trajectory splits and evaluation controls")
print("PASS: no invented training or benchmark improvements")

# ---------------------------------------------------
# 3. Corrupt in-memory copies and require rejection.
# ---------------------------------------------------

negative_tests = []


def mutate_manifest(label, update):
    changed = copy.deepcopy(manifest)
    update(changed)
    negative_tests.append((label, changed, document))


def mutate_text(label, original, replacement):

    pattern = r"\s+".join(
        re.escape(piece)
        for piece in original.split()
    )

    changed, count = re.subn(
        pattern,
        lambda match: replacement,
        document,
    )

    require(
        count == 1,
        "Negative-test target count invalid: " + label,
    )

    modified_manifest = copy.deepcopy(manifest)

    # Recompute the hash: semantic validation must reject
    # the corruption, not merely the file-hash check.
    modified_manifest["protocol_sha256"] = sha_text(changed)

    negative_tests.append(
        (label, modified_manifest, changed)
    )


mutate_manifest(
    "wrong Git checkpoint",
    lambda x: x.update(starting_commit="0000000"),
)

mutate_manifest(
    "incorrect catch-up date",
    lambda x: x.update(actual_preparation_date="2026-10-01"),
)

mutate_manifest(
    "invented sixth reasoning field",
    lambda x: x["field_names"].append("gripper"),
)

mutate_manifest(
    "gripper removed from action intention",
    lambda x: x.update(gripper_intention_in_u=False),
)

mutate_manifest(
    "fabricated semantic readiness",
    lambda x: x["training_readiness_gates"].update(
        G1_field_semantics="verified"
    ),
)

mutate_manifest(
    "fabricated native-loss readiness",
    lambda x: x["training_readiness_gates"].update(
        G4_native_training_loss="verified"
    ),
)

mutate_manifest(
    "removed leakage-prevention gate",
    lambda x: x["training_readiness_gates"].pop(
        "G3_leakage_safe_splits"
    ),
)

mutate_manifest(
    "fabricated real training completion",
    lambda x: x.update(
        actual_pretrained_policy_training_completed=True
    ),
)

mutate_manifest(
    "fabricated learned faithfulness improvement",
    lambda x: x.update(
        learned_faithfulness_improvement_demonstrated=True
    ),
)

mutate_manifest(
    "fabricated generalization",
    lambda x: x.update(
        heldout_generalization_demonstrated=True
    ),
)

mutate_manifest(
    "fabricated success improvement",
    lambda x: x.update(
        benchmark_task_success_improvement_demonstrated=True
    ),
)

mutate_manifest(
    "fabricated training steps",
    lambda x: x.update(additional_adapter_training_steps=100),
)

mutate_manifest(
    "fabricated model inferences",
    lambda x: x.update(additional_model_inferences=10),
)

mutate_manifest(
    "fabricated simulator executions",
    lambda x: x.update(additional_simulator_actions=20),
)

mutate_manifest(
    "incorrect fixed-probe inference count",
    lambda x: x[
        "historical_real_inferences_by_experiment"
    ].update(fixed_probe=11),
)

mutate_manifest(
    "incorrect cumulative inference count",
    lambda x: x.update(historical_real_inferences_total=20),
)

mutate_manifest(
    "missing evidence source",
    lambda x: x["source_file_sha256"].pop(
        "outputs/day14/01_real_checkpoint_baseline.json"
    ),
)

mutate_manifest(
    "modified source fingerprint",
    lambda x: x["source_file_sha256"].update({
        "src/reasoning/learned_state_adapter.py": "0" * 64
    }),
)

mutate_text(
    "invented sixth field in narrative",
    "Gripper intention is represented within the existing "
    "action-intention field `u_t`; it is not a sixth field.",
    "Gripper intention is a sixth independent reasoning field.",
)

mutate_text(
    "unreviewed synthetic annotations",
    "No annotation dataset is declared ready solely because "
    "the repository contains experimental probe IDs.",
    "Synthetic probe IDs constitute a verified dataset.",
)

mutate_text(
    "future-observation leakage",
    "Annotations must not use future observations, terminal "
    "success labels, or post-action consequences as if they "
    "were available to the acting policy at time t.",
    "Annotations should use future task-success information.",
)

mutate_text(
    "random-frame split leakage",
    "Use **episode/trajectory-level separation** as the "
    "minimum splitting unit.",
    "Use independent random frame-level splits.",
)

mutate_text(
    "toy loss misrepresented as real training loss",
    "The Day 13 toy MSE loss must **not** be assumed to "
    "be the correct training objective for the real policy.",
    "The Day 13 toy MSE is the confirmed real-policy loss.",
)

mutate_text(
    "allow backbone updates",
    "The frozen pretrained parameters receive no updates.",
    "The pretrained backbone may be updated without review.",
)

mutate_text(
    "remove baseline-preservation requirement",
    "The zero-initialized output preserves the baseline "
    "at initialization under the tested input conditions.",
    "Baseline preservation is unnecessary.",
)

mutate_text(
    "promote action L2 to causal evidence",
    "An increased L2 difference is not by itself "
    "evidence of improved faithfulness.",
    "An increased L2 difference proves causal faithfulness.",
)

mutate_text(
    "incorrect independent sample interpretation",
    "Repeated noise seeds on the same archived state "
    "are not independent tasks.",
    "Repeated seeds on one state are independent tasks.",
)

mutate_text(
    "authorize training before readiness",
    "Do not start real adapter training while any "
    "required gate is unverified.",
    "Real training may start before gate verification.",
)

mutate_text(
    "fabricated result in protocol",
    "No new adapter optimization, pretrained policy model "
    "inference, simulator action, generalization finding, "
    "or benchmark improvement is claimed here.",
    "The trained model improved generalization and success.",
)

for label, altered_manifest, altered_document in negative_tests:
    try:
        validate(altered_manifest, altered_document)
    except (ValueError, KeyError, TypeError):
        print("PASS rejected:", label)
    else:
        raise AssertionError(
            "Corrupted protocol unexpectedly accepted: " + label
        )

require(
    sha_file(PROTOCOL) == manifest["protocol_sha256"],
    "Verified protocol changed during negative tests",
)

require(
    sha_file(form) == midterm["original_form_sha256"],
    "Original UESTC form changed",
)

print()
print("Archived inference counts: 2 + 3 + 6 = 11 PASS")
print("Protocol source fingerprints: 13/13 PASS")
print("Training readiness: 7/7 UNVERIFIED")
print(
    f"Independent negative tests: "
    f"{len(negative_tests)}/{len(negative_tests)} PASS"
)
print("Additional inference/training/simulator actions: 0")
print("Original UESTC Word form: unchanged")
print("DAY 16 BLOCK 3 INDEPENDENT VERIFICATION: PASS")
