"""Final September 27 manuscript and evidence quality gate.

Read-only. No model inference or simulator execution.
"""

import json
import math
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/day12"

paper_path = ROOT / "papers/paper1/preliminary_methods_results_2026-09-27.md"
midterm_path = ROOT / "notes/day12_midterm_evidence_package.md"

paper = paper_path.read_text(encoding="utf-8")
midterm = midterm_path.read_text(encoding="utf-8")

components = json.loads(
    (OUT / "04_field_component_diagnostics.json").read_text()
)
sensitivity = json.loads(
    (OUT / "06_field_control_sensitivity.json").read_text()
)

expected = {
    "target_entity_swap": (
        "Target-entity swap",
        0.0932873657, 0.0046650021, 0.0042113662,
    ),
    "spatial_relation_reversal": (
        "Spatial-relation reversal",
        0.0445587266, 0.0024041282, 0.0021710594,
    ),
    "action_intention_reversal": (
        "Action-intention reversal",
        0.0533194387, 0.0034394199, 0.0027283231,
    ),
    "gripper_intention_change": (
        "Gripper-intention change",
        0.0080148858, 0.0013548532, 0.0020518064,
    ),
    "expected_state_change": (
        "Expected-state change",
        0.0285572278, 0.0046715989, 0.0031981150,
    ),
}

assert components["num_comparison_rows"] == 165
assert components["num_state_seed_groups"] == 15

for condition, (label, translation, rotation, gripper) in expected.items():
    record = components["condition_summaries"][condition]

    values = (
        record["translation_l2"]["mean"],
        record["rotation_l2"]["mean"],
        record["gripper_abs"]["mean"],
    )

    for actual, target in zip(values, (translation, rotation, gripper)):
        assert math.isclose(actual, target, rel_tol=0, abs_tol=1e-8)

    manuscript_row = (
        f"| {label} | {translation:.10f} | "
        f"{rotation:.10f} | {gripper:.10f} |"
    )
    assert manuscript_row in paper, f"Missing or inconsistent row: {condition}"

    print("PASS component row:", condition)

assert math.isclose(
    sensitivity["three_control_comparison"]["mean"],
    -0.012643383927817954,
    rel_tol=0,
    abs_tol=1e-12,
)

assert math.isclose(
    sensitivity["two_control_comparison"]["mean"],
    0.0053330208294755915,
    rel_tol=0,
    abs_tol=1e-12,
)

required_paper_terms = [
    "pi_pretrained(I, C(L, r), epsilon)",
    "has not acquired a separately trained",
    "three sampling-noise seeds",
    "ready gripping",
    "No such learned-model improvement is claimed here.",
    "## 8. Limitations",
]

normalized_paper = " ".join(paper.casefold().split())
for term in required_paper_terms:
    assert " ".join(term.casefold().split()) in normalized_paper, (
        f"Missing manuscript qualification: {term}"
    )

required_midterm_terms = [
    "130 genuine new",
    "165 intervention/control",
    "learned reasoning-conditioned pathway has",
    "not yet been implemented",
    "not a completed full-task",
]

normalized_midterm = " ".join(midterm.casefold().split())
for term in required_midterm_terms:
    assert " ".join(term.casefold().split()) in normalized_midterm, (
        f"Missing midterm qualification: {term}"
    )

print("PASS: manuscript and midterm scientific qualifications")

figures = [
    "06_semantic_translation_components.png",
    "06_semantic_gripper_components.png",
    "06_g_control_exclusion_paired.png",
]

for filename in figures:
    path = OUT / "figures" / filename
    data = path.read_bytes()

    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    assert data[12:16] == b"IHDR"

    width, height = struct.unpack(">II", data[16:24])
    assert width >= 600 and height >= 300
    assert len(data) > 10000

    print(f"PASS figure integrity: {filename} ({width}x{height})")

print("\nFINAL PAPER QUALITY GATE: PASS")
print("Note: PNG integrity checks do not replace visual inspection.")
