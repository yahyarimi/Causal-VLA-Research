"""
September 30 — Block 3 documentation.

Records independently verified preliminary results without changing
historical manuscripts, source evidence, or prior checkpoint manifests.
"""

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

DRAFT = ROOT / "papers/paper1/results_discussion_draft_2026-09-30.md"
METRICS = ROOT / "outputs/day15/07_results_recomputed_metrics.json"
MANIFEST = ROOT / "outputs/day15/07_results_source_manifest.json"
VERIFICATION = ROOT / "outputs/day15/08_results_verification.txt"

GENERATION_FAILURE = (
    ROOT / "outputs/day15/07_results_generation_initial_failure.txt"
)
VERIFICATION_FAILURE = (
    ROOT / "outputs/day15/08_results_verification_initial_failure.txt"
)

NOTE = ROOT / "notes/day15_block3_results_interpretation.md"
DAILY = ROOT / "reports/daily/2026-09-30.md"
LEDGER = ROOT / "notes/paper1/claim_evidence_ledger.md"

DAILY_HEADING = (
    "## Block 3 — Preliminary Results and Scientific Discussion"
)

LEDGER_HEADING = (
    "## September 30 — Independently Verified Paper 1 Results"
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def write_new_or_identical(path, content):
    if path.exists():
        require(
            path.read_text(encoding="utf-8") == content,
            "Existing research note differs: " + str(path),
        )
        print("Already correct:", path.relative_to(ROOT))
    else:
        atomic_write(path, content)
        print("Created:", path.relative_to(ROOT))


def append_once(path, heading, section):
    require(path.is_file(), "Living document missing: " + str(path))

    current = path.read_text(encoding="utf-8")

    require(
        current.count(heading) <= 1,
        "Duplicate section heading in " + str(path),
    )

    if heading in current:
        require(
            section.strip() in current,
            "Previously recorded section differs: " + str(path),
        )
        print("Already recorded:", path.relative_to(ROOT))
        return

    atomic_write(
        path,
        current.rstrip() + "\n\n" + section.strip() + "\n",
    )
    print("Updated:", path.relative_to(ROOT))


verification = VERIFICATION.read_text(encoding="utf-8")

for required in (
    "Source-file fingerprints: 12/12 PASS",
    "Historical comparison vectors: 165/165 PASS",
    "Lexical-control paired groups: 15/15 PASS",
    "Real-checkpoint action metrics: 4/4 PASS",
    "Independent negative tests: 14/14 PASS",
    "SEPTEMBER 30 BLOCK 3 INDEPENDENT VERIFICATION: PASS",
):
    require(
        required in verification,
        "Missing verification result: " + required,
    )

require(
    GENERATION_FAILURE.is_file()
    and "TypeError" in GENERATION_FAILURE.read_text(
        encoding="utf-8"
    ),
    "Initial generator failure is not preserved",
)

require(
    VERIFICATION_FAILURE.is_file()
    and "NameError" in VERIFICATION_FAILURE.read_text(
        encoding="utf-8"
    ),
    "Initial verifier failure is not preserved",
)

manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
metrics = json.loads(METRICS.read_text(encoding="utf-8"))

require(
    manifest["schema_version"]
    == "day15_block3_results_source_manifest_v1",
    "Unexpected source manifest schema",
)

require(
    metrics["schema_version"]
    == "day15_block3_recomputed_results_v1",
    "Unexpected recomputed metrics schema",
)

require(
    len(manifest["source_file_sha256"]) == 12,
    "Unexpected number of source files",
)

require(
    sha256(METRICS) == manifest["metrics_sha256"],
    "Recomputed metrics fingerprint mismatch",
)

require(DRAFT.is_file(), "Results manuscript is missing")

for relative_path, expected in manifest["source_file_sha256"].items():
    require(
        sha256(ROOT / relative_path) == expected,
        "Source fingerprint changed: " + relative_path,
    )

historical = metrics["historical"]
real = metrics["real_checkpoint"]

require(
    historical["comparison_rows"] == 165
    and historical["paired_groups"] == 15,
    "Historical experiment scope changed",
)

require(
    historical["control_sensitivity"]["three_controls"][
        "negative_count"
    ] == 15,
    "Three-control negative-pair count changed",
)

require(
    historical["control_sensitivity"]["filtered_two_controls"][
        "positive_count"
    ] == 14,
    "Filtered-control positive-pair count changed",
)

require(
    real["first_action_inferences"] == 11
    and real["probe_trained"] is False
    and real["semantic_validity_established"] is False
    and real["adapter_training_steps"] == 0
    and real["simulator_actions"] == 0,
    "September 29 experimental scope changed",
)

note = """# Day 15 — Block 3: Preliminary Results and Scientific Discussion

Date: September 30, 2026

## Objective

Reconstruct the preliminary Paper 1 results from archived
experimental records, prepare the results and discussion manuscript,
and independently verify numerical and scientific claims.

## Work completed

Generated the preliminary results and discussion draft, recomputed
metrics report, and twelve-source SHA-256 evidence manifest.

Independently reconstructed all 165 historical first-action
comparison vectors across five archived states and three
sampling-noise seeds.

Verified fifteen expected-state lexical-control pairs and all four
recorded September 29 real-checkpoint action measurements.

The two experimental pathways remain separate:

1. Historical reasoning-conditioned task-text diagnostics.
2. Original-instruction, separately supplied adapter experiments.

Earlier short-horizon simulator feasibility evidence remains a
third, separately described evidence category.

## Principal historical finding

The combined semantic-intervention mean first-action L2 is
0.0459959472. The combined same-length surface-control mean is
0.0418104334. Their descriptive difference is +0.0041855138.

The semantic-minus-surface ordering changes across the three
tested noise seeds, so stable separation is not established.

For the expected-state translation comparison, retaining all
three lexical controls produces a mean paired contrast of
-0.0126433839, with 0/15 positive pairs.

Excluding the potentially meaning-changing 'ready gripping'
control produces +0.0053330208, with 14/15 positive pairs.

This demonstrates sensitivity to control selection. It does
not prove independent semantic equivalence of the remaining
controls or establish population-level statistical significance.

## Real-checkpoint technical results

The original-instruction baseline repeats exactly.

Zero-adapter and restored-baseline first actions preserve the
original reference prediction.

The fixed, untrained nonzero probe yields independently
recomputed normalized first-action L2 differences of
0.534454846213 for activation and 0.542338997084 for the
single categorical-ID change.

Corresponding postprocessed first-action distances are
0.146366214769 and 0.161583914040.

These are technical sensitivity measurements, not demonstrated
semantically correct object responses or learned causal
reasoning-action faithfulness.

Eleven real-checkpoint first-action inferences were recorded
on September 29, with zero adapter-training steps and zero
simulator actions during those experiments.

## Separate simulation evidence

Earlier experiments recorded 25 genuine learned-policy
short-horizon simulator actions. A recorded five-step rollout
did not achieve task success.

These data must not be pooled with offline first-action
diagnostics or presented as full LIBERO benchmark results.

## Independent verification

All twelve source fingerprints, 165 historical action vectors,
fifteen lexical-control paired groups, and four real-checkpoint
action measurements passed independent checks.

Fourteen deliberate in-memory corruption/rejection tests passed.

An initial generator failure concerned a Python generator passed
to len(). An initial verifier failure concerned a variable used
outside its scope. Both implementation errors were corrected.
Their original failure logs were retained for traceability.

Neither correction changed the historical evidence.

## Scientific boundaries

The results are descriptive repeated paired measurements from
five archived states of one task. The observations are not
165 independent robot trials.

Action differences alone do not establish causal faithfulness,
physically appropriate direction, or task success.

The adapter has not been trained or independently semantically
validated. No improved held-out generalization is claimed.

## Evidence

- papers/paper1/results_discussion_draft_2026-09-30.md
- outputs/day15/07_results_recomputed_metrics.json
- outputs/day15/07_results_source_manifest.json
- outputs/day15/08_results_verification.txt
- outputs/day15/07_results_generation_initial_failure.txt
- outputs/day15/08_results_verification_initial_failure.txt

## Next stage

Block 4 will consolidate the paper's preliminary sections,
perform an independent cross-section consistency review,
update the midterm evidence tracker, and close the day's
research with a clean Git checkpoint.
"""

daily_section = f"""{DAILY_HEADING}

- Generated the Paper 1 preliminary results and scientific
  discussion draft.
- Independently reconstructed 165 historical first-action
  comparison vectors over 15 paired state/seed groups.
- Verified all 15 expected-state lexical-control comparisons.
- Documented reversal of the descriptive control contrast when
  the potentially meaning-changing 'ready gripping' control
  is excluded.
- Independently recalculated all four September 29
  real-checkpoint adapter measurements.
- Preserved the distinction between historical prompt
  diagnostics, frozen-adapter technical validation, and earlier
  simulator feasibility evidence.
- Verified 12/12 source fingerprints and rejected all
  14 deliberately corrupted test cases.
- Preserved the initial generator and verifier failure logs
  and documented their implementation corrections.
- No additional model inference, adapter training, or
  simulator actions.
- Final Block 3 Git checkpoint is required before Block 4.
"""

ledger_section = f"""{LEDGER_HEADING}

**Status:** Descriptive preliminary results; independently
reconstructed from archived evidence. Not a submitted publication
or a trained-adapter performance demonstration.

Primary manuscript:
`papers/paper1/results_discussion_draft_2026-09-30.md`

Numerical evidence:
`outputs/day15/07_results_recomputed_metrics.json`

Source fingerprint manifest:
`outputs/day15/07_results_source_manifest.json`

Independent verification:
`outputs/day15/08_results_verification.txt`

Historical evidence: 165 first-action comparisons from
15 paired state/seed groups. The combined semantic-minus-surface
mean is +0.0041855138; its ordering changes across seeds.

The expected-state comparison is -0.0126433839 using all
three lexical controls and +0.0053330208 after excluding
'ready gripping'. This is a control-selection sensitivity
result, not proof of independently validated paraphrases.

Separate frozen-adapter technical evidence supports exact
zero-output baseline preservation and measured first-action
sensitivity to a synthetic categorical input change.

No supervised adapter learning, semantic causal faithfulness,
held-out generalization, or benchmark success has been
demonstrated by those tests.

Earlier 25 simulator actions remain separate feasibility evidence.

The Block 3 source manifest fingerprints twelve fixed research
sources. Earlier checkpoint manifests are preserved unchanged.
"""

write_new_or_identical(NOTE, note)

append_once(DAILY, DAILY_HEADING, daily_section)

append_once(LEDGER, LEDGER_HEADING, ledger_section)

for relative_path, expected in manifest["source_file_sha256"].items():
    require(
        sha256(ROOT / relative_path) == expected,
        "Source changed after documentation: " + relative_path,
    )

require(
    sha256(METRICS) == manifest["metrics_sha256"],
    "Metrics changed after documentation",
)

print()
print("Verified research source fingerprints: 12/12")
print("Recorded independent negative tests: 14/14")
print("Historical source files modified by documentation: 0")
print("SEPTEMBER 30 BLOCK 3 DOCUMENTATION: PASS")
