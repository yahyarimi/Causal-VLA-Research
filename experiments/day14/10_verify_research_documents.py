"""
September 29 — Block 4 final independent documentation verifier.

Recomputes quantitative claims directly from saved action vectors,
validates the cross-block evidence manifest, and checks the new
Paper 1 addendum and October 1 midterm snapshot.

Negative tests operate exclusively on in-memory copies.

No pretrained inference, adapter training, simulator actions,
or changes to research documents.
"""

import copy
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/day14"

AUDIT_PATH = OUT / "08_crossblock_evidence_audit.json"
BASELINE_PATH = OUT / "01_real_checkpoint_baseline.json"
ZERO_PATH = OUT / "03_zero_adapter_real_integration.json"
PREFLIGHT_PATH = OUT / "05_fixed_probe_adapter_preflight.json"
PROBE_PATH = OUT / "06_real_fixed_probe_inference.json"

PAPER_PATH = (
    ROOT / "papers/paper1/"
    "real_checkpoint_adapter_addendum_2026-09-29.md"
)

MIDTERM_PATH = (
    ROOT / "reports/midterm/2026-10-01_evidence_snapshot.md"
)

DAILY_PATH = ROOT / "reports/daily/2026-09-29.md"
LEDGER_PATH = ROOT / "notes/paper1/claim_evidence_ledger.md"

OBS_PATH = (
    ROOT / "outputs/day10/"
    "multistate_observations/task_00_state_00.npz"
)

NOISE_PATH = ROOT / "outputs/day12/noise_seed_20260925.npy"

WEIGHTS_PATH = (
    Path.home()
    / "msc_thesis/checkpoints/smolvla_libero/model.safetensors"
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(4 * 1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def sha256_array(array):
    return hashlib.sha256(
        np.ascontiguousarray(array).tobytes()
    ).hexdigest()


def vector(record, key):
    value = np.asarray(record[key], dtype=np.float32)

    require(
        value.shape == (7,) and np.isfinite(value).all(),
        "Invalid saved action vector: " + key,
    )

    hash_key = (
        "normalized_action_sha256"
        if key == "normalized_first_action"
        else "postprocessed_action_sha256"
    )

    require(
        sha256_array(value) == record[hash_key],
        "Action fingerprint mismatch: " + key,
    )

    return value


def action_l2(first, second, key):
    difference = (
        vector(first, key).astype(np.float64)
        - vector(second, key).astype(np.float64)
    )

    return float(np.linalg.norm(difference))


def normalized_whitespace(value):
    return " ".join(value.split())


baseline = read_json(BASELINE_PATH)
zero = read_json(ZERO_PATH)
preflight = read_json(PREFLIGHT_PATH)
probe = read_json(PROBE_PATH)
audit = read_json(AUDIT_PATH)

paper = PAPER_PATH.read_text(encoding="utf-8")
midterm = MIDTERM_PATH.read_text(encoding="utf-8")
daily = DAILY_PATH.read_text(encoding="utf-8")
ledger = LEDGER_PATH.read_text(encoding="utf-8")

verification_files = {
    "block1": OUT / "02_real_checkpoint_baseline_verification.txt",
    "block2": OUT / "04_zero_adapter_integration_verification.txt",
    "block3": OUT / "07_real_fixed_probe_verification.txt",
}

verification_logs = {
    name: path.read_text(encoding="utf-8")
    for name, path in verification_files.items()
}

# Recalculate all four measurements directly from the six
# saved first-action records, independently of the audit JSON.
a, z, p, q, r, c = probe["records"]

calculated = {
    "normalized_probe_activation_l2": action_l2(
        p, a, "normalized_first_action"
    ),
    "normalized_reasoning_id_change_l2": action_l2(
        q, p, "normalized_first_action"
    ),
    "postprocessed_probe_activation_l2": action_l2(
        p, a, "postprocessed_first_action"
    ),
    "postprocessed_reasoning_id_change_l2": action_l2(
        q, p, "postprocessed_first_action"
    ),
}

# The evidence manifest must refer to exactly the original
# eleven September 29 experiment/verification artifacts.
expected_evidence_names = {
    "01_real_checkpoint_baseline.json",
    "01_real_checkpoint_baseline.txt",
    "02_real_checkpoint_baseline_verification.txt",
    "03_zero_adapter_real_integration.json",
    "03_zero_adapter_real_integration.txt",
    "04_zero_adapter_integration_verification.txt",
    "05_fixed_probe_adapter_preflight.json",
    "05_fixed_probe_adapter_preflight.txt",
    "06_real_fixed_probe_inference.json",
    "06_real_fixed_probe_inference.txt",
    "07_real_fixed_probe_verification.txt",
}

expected_evidence_paths = {
    f"outputs/day14/{name}"
    for name in expected_evidence_names
}

expected_log_markers = {
    "block1": (
        "Negative/rejection tests: 4/4 PASS",
        "INDEPENDENT REAL-CHECKPOINT BASELINE VERIFICATION: PASS",
    ),
    "block2": (
        "Negative/rejection tests: 5/5 PASS",
        "INDEPENDENT ZERO-ADAPTER INTEGRATION VERIFICATION: PASS",
    ),
    "block3": (
        "Negative/rejection tests: 7/7 PASS",
        "INDEPENDENT REAL FIXED-PROBE VERIFICATION: PASS",
    ),
}


def verify(
    candidate_paper,
    candidate_midterm,
    candidate_audit,
    candidate_logs,
):
    # --------------------------------------------------------
    # A. Recompute file provenance, not just saved pass flags.
    # --------------------------------------------------------

    require(
        candidate_audit["schema_version"]
        == "day14_crossblock_evidence_audit_v1",
        "Incorrect cross-block audit schema",
    )

    require(
        candidate_audit["source_observation_file_sha256"]
        == sha256_file(OBS_PATH)
        == baseline["observation_file_sha256"],
        "Observation provenance mismatch",
    )

    noise = np.load(NOISE_PATH, allow_pickle=False)

    require(
        noise.shape == (1, 50, 32)
        and noise.dtype == np.float32
        and np.isfinite(noise).all(),
        "Invalid archived noise",
    )

    require(
        candidate_audit["source_noise_array_sha256"]
        == sha256_array(noise)
        == baseline["noise_array_sha256"],
        "Noise provenance mismatch",
    )

    require(
        candidate_audit["source_checkpoint_weights_sha256"]
        == sha256_file(WEIGHTS_PATH)
        == baseline["checkpoint_weights_sha256"],
        "Checkpoint provenance mismatch",
    )

    require(
        candidate_audit["probe_parameter_sha256"]
        == preflight["adapter_parameter_sha256"]
        == probe["adapter_parameter_sha256_before"]
        == probe["adapter_parameter_sha256_after"],
        "Frozen probe fingerprint mismatch",
    )

    manifest = candidate_audit["evidence_file_sha256"]

    require(
        set(manifest) == expected_evidence_paths,
        "Audit evidence manifest incomplete or unexpected",
    )

    for relative_path, expected_hash in manifest.items():
        path = ROOT / relative_path

        require(path.is_file(), "Missing evidence file: " + relative_path)

        require(
            sha256_file(path) == expected_hash,
            "Evidence fingerprint mismatch: " + relative_path,
        )

    # --------------------------------------------------------
    # B. Independently check report scope and measurements.
    # --------------------------------------------------------

    total_inferences = sum(
        report["model_inferences"]
        for report in (baseline, zero, preflight, probe)
    )

    total_training = sum(
        report["adapter_training_steps"]
        for report in (baseline, zero, preflight, probe)
    )

    total_simulator_actions = sum(
        report["simulator_actions"]
        for report in (baseline, zero, preflight, probe)
    )

    require(total_inferences == 11, "Unexpected inference count")
    require(total_training == 0, "Unexpected training count")

    require(
        total_simulator_actions == 0,
        "Unexpected simulator-action count",
    )

    require(
        candidate_audit["full_checkpoint_first_action_inferences_recorded"]
        == total_inferences,
        "Incorrect audited inference count",
    )

    require(
        candidate_audit["adapter_training_steps_recorded"]
        == total_training,
        "Incorrect audited training count",
    )

    require(
        candidate_audit["simulator_actions_recorded"]
        == total_simulator_actions,
        "Incorrect audited simulator count",
    )

    require(
        candidate_audit["adapter_trained_on_demonstrations"] is False
        and candidate_audit[
            "reasoning_id_semantics_independently_validated"
        ] is False
        and candidate_audit[
            "robotic_task_success_evaluated_today"
        ] is False,
        "Scientific scope is overstated",
    )

    require(
        candidate_audit["reported_action_scope"]
        == "first_action_only",
        "Incorrect action-output scope",
    )

    for key, actual in calculated.items():
        require(
            np.isclose(
                candidate_audit["sensitivity_measurements"][key],
                actual,
                rtol=0,
                atol=1e-12,
            ),
            "Audited measurement mismatch: " + key,
        )

        require(
            np.isclose(
                probe["diagnostics"][key],
                actual,
                rtol=0,
                atol=1e-12,
            ),
            "Original experiment measurement mismatch: " + key,
        )

    require(
        len(zero["checks"]) == 9
        and all(zero["checks"].values())
        and len(probe["checks"]) == 11
        and all(probe["checks"].values()),
        "Original experiment quality gates are incomplete",
    )

    # --------------------------------------------------------
    # C. Check prior independent verification records.
    # --------------------------------------------------------

    for name, markers in expected_log_markers.items():
        log = candidate_logs[name]

        for marker in markers:
            require(
                marker in log,
                f"Missing verification marker in {name}: {marker}",
            )

    require(
        candidate_audit["prior_independent_negative_tests_recorded"]
        == {
            "block_1": 4,
            "block_2": 5,
            "block_3": 7,
        },
        "Incorrect prior negative-test totals",
    )

    # --------------------------------------------------------
    # D. Verify both new documents' exact numerical claims.
    # --------------------------------------------------------

    activation = calculated["normalized_probe_activation_l2"]
    id_change = calculated["normalized_reasoning_id_change_l2"]
    physical_activation = calculated[
        "postprocessed_probe_activation_l2"
    ]
    physical_id_change = calculated[
        "postprocessed_reasoning_id_change_l2"
    ]

    expected_paper_rows = (
        "| Nonzero adapter A versus original baseline "
        f"| {activation:.12f} | {physical_activation:.12f} |",
        "| Nonzero adapter B versus nonzero adapter A "
        f"| {id_change:.12f} | {physical_id_change:.12f} |",
    )

    for row in expected_paper_rows:
        require(
            candidate_paper.count(row) == 1,
            "Paper 1 has a missing or incorrect measurement row",
        )

    expected_midterm_values = (
        f"- Adapter activation, normalized: **{activation:.12f}**",
        f"- Single-field ID change, normalized: **{id_change:.12f}**",
        (
            "- Adapter activation, postprocessed: "
            f"**{physical_activation:.12f}**"
        ),
        (
            "- Single-field ID change, postprocessed: "
            f"**{physical_id_change:.12f}**"
        ),
    )

    for value in expected_midterm_values:
        require(
            candidate_midterm.count(value) == 1,
            "Midterm snapshot has a missing or incorrect measurement",
        )

    # --------------------------------------------------------
    # E. Check document coverage and claim boundaries.
    # --------------------------------------------------------

    required_paper_headings = (
        "## 1. Research question and technical objective",
        "## 2. Conditioning interface",
        "## 3. Reproducible experimental setup",
        "## 4. Three-stage technical validation",
        "## 5. Preliminary quantitative findings",
        "## 6. Interpretation and validity boundaries",
        "## 7. Next methodology requirements",
        "## 8. Evidence and reproducibility",
    )

    for heading in required_paper_headings:
        require(
            candidate_paper.count(heading) == 1,
            "Paper 1 heading missing or duplicated: " + heading,
        )

    required_midterm_headings = (
        "## Research direction",
        "## Verified September 29 progress",
        "## What the current results establish",
        "## Important limitations",
        "## Next methodological decisions",
        "## Material for the review",
    )

    for heading in required_midterm_headings:
        require(
            candidate_midterm.count(heading) == 1,
            "Midterm heading missing or duplicated: " + heading,
        )

    compact_paper = normalized_whitespace(candidate_paper)
    compact_midterm = normalized_whitespace(candidate_midterm)

    required_paper_statements = (
        "The adapter was not trained on robot demonstrations.",
        "one archived observation, one archived noise tensor, "
        "and first-action predictions.",
        "not a demonstration of learned causal reasoning-action faithfulness.",
        "The historical September 28 implementation addendum remains unchanged.",
    )

    for statement in required_paper_statements:
        require(
            statement in compact_paper,
            "Missing Paper 1 scientific qualification: " + statement,
        )

    required_midterm_statements = (
        "No adapter has yet been trained on real demonstrations.",
        "These results do not establish improved causal "
        "reasoning–action faithfulness, robotic task success, or generalization.",
        "This is a preparation document. It does not claim that the "
        "October 1 review or the September 30 manuscript draft has "
        "already been completed.",
        "These are proposed next steps, not completed outcomes.",
    )

    for statement in required_midterm_statements:
        require(
            statement in compact_midterm,
            "Missing midterm qualification: " + statement,
        )

    require(
        "Eleven actual pretrained-checkpoint first-action inferences"
        in compact_paper,
        "Paper 1 inference count missing",
    )

    require(
        "16 independent negative-test cases"
        in compact_paper,
        "Paper 1 verification count missing",
    )

    require(
        "11 actual pretrained-checkpoint first-action inferences"
        in compact_midterm,
        "Midterm inference count missing",
    )

    require(
        "16 previously passed independent negative-test cases"
        in compact_midterm,
        "Midterm verification count missing",
    )


def expect_rejection(name, test_paper, test_midterm, test_audit, test_logs):
    try:
        verify(test_paper, test_midterm, test_audit, test_logs)
    except ValueError as error:
        print(f"PASS rejected {name}: {error}")
        return

    raise AssertionError("Invalid document/evidence accepted: " + name)


print("=" * 76)
print("SEPTEMBER 29 — FINAL INDEPENDENT DOCUMENT VERIFICATION")
print("=" * 76)

verify(paper, midterm, audit, verification_logs)

print("PASS: evidence-file manifest and historical source provenance")
print("PASS: all four action measurements recalculated from saved vectors")
print("PASS: Paper 1 table agrees with independent measurements")
print("PASS: midterm numerical claims agree with independent measurements")
print("PASS: documentation retains the required scientific limitations")
print("PASS: previous verification and negative-test records")

# ------------------------------------------------------------
# Seven negative tests: each copy contains one deliberate fault.
# ------------------------------------------------------------

bad_paper_number = paper.replace(
    (
        "| Nonzero adapter A versus original baseline "
        f"| {calculated['normalized_probe_activation_l2']:.12f}"
    ),
    "| Nonzero adapter A versus original baseline | 0.000000000000",
    1,
)

expect_rejection(
    "altered Paper 1 action measurement",
    bad_paper_number,
    midterm,
    audit,
    verification_logs,
)

bad_midterm_number = midterm.replace(
    (
        "- Single-field ID change, normalized: "
        f"**{calculated['normalized_reasoning_id_change_l2']:.12f}**"
    ),
    "- Single-field ID change, normalized: **0.000000000000**",
    1,
)

expect_rejection(
    "altered midterm action measurement",
    paper,
    bad_midterm_number,
    audit,
    verification_logs,
)

bad_paper_scope = paper.replace(
    "The adapter was not trained on robot demonstrations.",
    "The adapter was trained on robot demonstrations.",
    1,
)

expect_rejection(
    "unsupported Paper 1 training claim",
    bad_paper_scope,
    midterm,
    audit,
    verification_logs,
)

bad_midterm_status = midterm.replace(
    "These are proposed next steps, not completed outcomes.",
    "These are completed outcomes.",
    1,
)

expect_rejection(
    "future work mislabeled complete",
    paper,
    bad_midterm_status,
    audit,
    verification_logs,
)

bad_manifest = copy.deepcopy(audit)
first_evidence = sorted(
    bad_manifest["evidence_file_sha256"]
)[0]

bad_manifest["evidence_file_sha256"][first_evidence] = "0" * 64

expect_rejection(
    "altered evidence-file fingerprint",
    paper,
    midterm,
    bad_manifest,
    verification_logs,
)

bad_metric = copy.deepcopy(audit)

bad_metric["sensitivity_measurements"][
    "normalized_probe_activation_l2"
] += 0.1

expect_rejection(
    "altered cross-block sensitivity value",
    paper,
    midterm,
    bad_metric,
    verification_logs,
)

bad_logs = copy.deepcopy(verification_logs)

bad_logs["block3"] = bad_logs["block3"].replace(
    "INDEPENDENT REAL FIXED-PROBE VERIFICATION: PASS",
    "INDEPENDENT REAL FIXED-PROBE VERIFICATION: FAIL",
)

expect_rejection(
    "altered previous independent-verification result",
    paper,
    midterm,
    audit,
    bad_logs,
)

# Verify integration of Block 4 into the existing daily record
# and claim-evidence ledger.
require(
    daily.count(
        "## Block 4 — Cross-Block Consolidation and Writing Preparation"
    ) == 1,
    "Daily research report has missing/duplicate Block 4 section",
)

require(
    ledger.count(
        "## September 29 — Consolidated Real-Checkpoint Evidence"
    ) == 1,
    "Paper 1 ledger has missing/duplicate consolidated section",
)

print()
for key, value in calculated.items():
    print(f"{key}: {value}")

print()
print("Audited evidence files: 11/11 PASS")
print("Independent document/evidence rejection tests: 7/7 PASS")
print("Additional pretrained-model inferences: 0")
print("Additional adapter-training steps: 0")
print("Additional simulator actions: 0")
print("SEPTEMBER 29 FINAL DOCUMENTATION VERIFICATION: PASS")
