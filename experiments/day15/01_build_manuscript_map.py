"""
September 30 — Block 1.

Build a Paper 1 manuscript blueprint and claim–evidence map.

Reads historical research documents and experiment outputs.
Does not modify historical documents, train models, or run inference.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

BLUEPRINT = (
    ROOT / "papers/paper1/manuscript_blueprint_2026-09-30.md"
)

MAP_PATH = ROOT / "outputs/day15/01_manuscript_evidence_map.json"

SOURCES = [
    "papers/paper1/methodology_foundation.md",
    "papers/paper1/preliminary_methods_results_2026-09-27.md",
    "papers/paper1/adapter_methods_addendum_2026-09-28.md",
    "papers/paper1/real_checkpoint_adapter_addendum_2026-09-29.md",
    "notes/paper1/claim_evidence_ledger.md",
    "notes/day09_midterm_evidence.md",
    "notes/day12_midterm_evidence_package.md",
    "outputs/day12/01_archived_evidence_audit.json",
    "outputs/day12/03_multiseed_verified_aggregate.json",
    "outputs/day12/04_field_component_diagnostics.json",
    "outputs/day12/05_action_path_audit.txt",
    "outputs/day12/06_field_control_sensitivity.json",
    "outputs/day14/01_real_checkpoint_baseline.json",
    "outputs/day14/03_zero_adapter_real_integration.json",
    "outputs/day14/05_fixed_probe_adapter_preflight.json",
    "outputs/day14/06_real_fixed_probe_inference.json",
    "outputs/day14/08_crossblock_evidence_audit.json",
    "reports/midterm/2026-10-01_evidence_snapshot.md",
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(relative_path):
    return json.loads(
        (ROOT / relative_path).read_text(encoding="utf-8")
    )


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def action(record, key):
    value = np.asarray(record[key], dtype=np.float32)

    require(
        value.shape == (7,) and np.isfinite(value).all(),
        "Invalid recorded seven-dimensional action",
    )

    return value


def action_distance(first, second, key):
    difference = (
        action(first, key).astype(np.float64)
        - action(second, key).astype(np.float64)
    )

    return float(np.linalg.norm(difference))


def write_new(path, content):
    require(
        not path.exists(),
        f"Refusing to overwrite existing output: {path}",
    )

    temporary = path.with_suffix(path.suffix + ".tmp")

    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


print("=" * 76)
print("SEPTEMBER 30 — PAPER 1 MANUSCRIPT EVIDENCE MAPPING")
print("=" * 76)

# Verify source availability before creating either output.
missing = [
    name for name in SOURCES
    if not (ROOT / name).is_file()
]

require(
    not missing,
    "Missing historical evidence:\n" + "\n".join(missing),
)

require(
    not BLUEPRINT.exists() and not MAP_PATH.exists(),
    "An output already exists; review before rerunning.",
)

manifest = {
    name: sha256_file(ROOT / name)
    for name in SOURCES
}

historical_text = (
    ROOT
    / "papers/paper1/preliminary_methods_results_2026-09-27.md"
).read_text(encoding="utf-8")

for expected in (
    "165 comparison rows",
    "0.0459959472",
    "0.0418104334",
    "0.1201834280",
):
    require(
        expected in historical_text,
        "Historical manuscript evidence missing: " + expected,
    )

baseline = read_json(
    "outputs/day14/01_real_checkpoint_baseline.json"
)

zero = read_json(
    "outputs/day14/03_zero_adapter_real_integration.json"
)

preflight = read_json(
    "outputs/day14/05_fixed_probe_adapter_preflight.json"
)

probe = read_json(
    "outputs/day14/06_real_fixed_probe_inference.json"
)

audit = read_json(
    "outputs/day14/08_crossblock_evidence_audit.json"
)

require(
    baseline["normalized_first_action_exact_repeat"] is True
    and baseline["postprocessed_first_action_exact_repeat"] is True,
    "Block 1 archived baseline failed",
)

require(
    zero["all_checks_passed"] is True
    and len(zero["checks"]) == 9
    and all(zero["checks"].values()),
    "Block 2 archived integration failed",
)

require(
    probe["all_experimental_validity_checks_passed"] is True
    and len(probe["checks"]) == 11
    and all(probe["checks"].values()),
    "Block 3 archived experiment failed",
)

require(
    audit["full_checkpoint_first_action_inferences_recorded"] == 11,
    "September 29 inference count mismatch",
)

require(
    audit["adapter_training_steps_recorded"] == 0
    and audit["simulator_actions_recorded"] == 0,
    "September 29 experimental scope mismatch",
)

require(
    preflight["adapter_parameter_sha256"]
    == probe["adapter_parameter_sha256_before"]
    == probe["adapter_parameter_sha256_after"],
    "Fixed probe fingerprint mismatch",
)

a, z, p, q, r, c = probe["records"]

for key in (
    "normalized_first_action",
    "postprocessed_first_action",
):
    reference = action(baseline["records"][0], key)

    require(
        all(
            np.array_equal(action(item, key), reference)
            for item in (a, z, c)
        ),
        "Archived baseline/zero/restored mismatch",
    )

    require(
        np.array_equal(action(p, key), action(r, key)),
        "Fixed-probe repeat mismatch",
    )

metrics = {
    "normalized_probe_activation_l2": action_distance(
        p, a, "normalized_first_action"
    ),
    "normalized_reasoning_id_change_l2": action_distance(
        q, p, "normalized_first_action"
    ),
    "postprocessed_probe_activation_l2": action_distance(
        p, a, "postprocessed_first_action"
    ),
    "postprocessed_reasoning_id_change_l2": action_distance(
        q, p, "postprocessed_first_action"
    ),
}

for name, value in metrics.items():
    require(
        np.isclose(
            value,
            audit["sensitivity_measurements"][name],
            rtol=0,
            atol=1e-12,
        ),
        "September 29 audit metric mismatch: " + name,
    )

claims = [
    {
        "id": "C01",
        "topic": "Fixed-noise experimental control",
        "status": "historical verified diagnostic evidence",
        "sources": [
            "papers/paper1/methodology_foundation.md",
            "outputs/day12/01_archived_evidence_audit.json",
        ],
        "boundary": (
            "Five tested initial states; do not generalize "
            "to all tasks or checkpoints."
        ),
    },
    {
        "id": "C02",
        "topic": "Three-seed prompt-based intervention diagnostics",
        "status": "historical preliminary descriptive finding",
        "sources": [
            "papers/paper1/preliminary_methods_results_2026-09-27.md",
            "outputs/day12/03_multiseed_verified_aggregate.json",
            "outputs/day12/06_field_control_sensitivity.json",
        ],
        "boundary": (
            "Reasoning fields were compiled into task text. "
            "Lexical controls have semantic-validity limitations."
        ),
    },
    {
        "id": "C03",
        "topic": "Short-horizon learned-policy simulator feasibility",
        "status": "separate earlier infrastructure evidence",
        "sources": [
            "notes/day09_midterm_evidence.md",
            "notes/day12_midterm_evidence_package.md",
        ],
        "boundary": (
            "Twenty-five recorded simulator actions are not "
            "a full benchmark success-rate measurement."
        ),
    },
    {
        "id": "C04",
        "topic": "Initial separately specified adapter implementation",
        "status": "synthetic engineering validation",
        "sources": [
            "papers/paper1/adapter_methods_addendum_2026-09-28.md",
        ],
        "boundary": (
            "September 28 addendum is a historical snapshot. "
            "Synthetic validation does not establish real-policy improvement."
        ),
    },
    {
        "id": "C05",
        "topic": "Actual pretrained original-instruction baseline",
        "status": "real-checkpoint technical evidence",
        "sources": [
            "outputs/day14/01_real_checkpoint_baseline.json",
            "outputs/day14/08_crossblock_evidence_audit.json",
        ],
        "boundary": (
            "First action only, one observation and one archived noise."
        ),
    },
    {
        "id": "C06",
        "topic": "Zero-initialized adapter identity preservation",
        "status": "real-checkpoint technical evidence",
        "sources": [
            "outputs/day14/03_zero_adapter_real_integration.json",
            "outputs/day14/08_crossblock_evidence_audit.json",
        ],
        "boundary": (
            "No learned reasoning-conditioning performance demonstrated."
        ),
    },
    {
        "id": "C07",
        "topic": "Nonzero probe activation and categorical-ID sensitivity",
        "status": "real-checkpoint untrained sensitivity evidence",
        "sources": [
            "outputs/day14/05_fixed_probe_adapter_preflight.json",
            "outputs/day14/06_real_fixed_probe_inference.json",
            "outputs/day14/08_crossblock_evidence_audit.json",
        ],
        "boundary": (
            "Fixed synthetic IDs and untrained weights. "
            "Not evidence of semantic or causal reasoning-action faithfulness."
        ),
    },
]

map_data = {
    "schema_version": "day15_manuscript_evidence_map_v1",
    "date": "2026-09-30",
    "block": 1,
    "starting_checkpoint": "f936f66",
    "manuscript_status": "preliminary_not_submitted",
    "manuscript_role": "measurement_and_controlled_diagnosis",
    "tracks": [
        {
            "id": "historical_prompt_diagnostics",
            "interface": "pi_pretrained(I, C(L,r), epsilon)",
            "states": 5,
            "noise_seeds": 3,
            "state_seed_groups": 15,
            "comparison_rows_reported_in_historical_draft": 165,
            "values_reported_in_historical_draft": {
                "semantic_intervention_mean_l2": 0.0459959472,
                "surface_control_mean_l2": 0.0418104334,
                "original_paraphrase_mean_l2": 0.1201834280,
            },
        },
        {
            "id": "separately_supplied_adapter_probe",
            "interface": "h_state + Delta_phi(r)",
            "full_checkpoint_first_action_inferences": 11,
            "training_steps": 0,
            "simulator_actions": 0,
            "fixed_probe_trained": False,
            "categorical_semantics_validated": False,
            "sensitivity_measurements": metrics,
        },
    ],
    "claims": claims,
    "open_protocol_issue": (
        "Specify the relationship between the gripper-intention "
        "diagnostic intervention and the five-field reasoning "
        "representation; do not invent a sixth learned field."
    ),
    "unresolved_requirements": [
        "Independent semantic review of categorical labels and controls",
        "Supervised training protocol and objective",
        "Frozen pretrained-parameter contract",
        "Held-out multi-state and multi-seed evaluation",
        "Action-direction and gripper-command validation",
        "Separate closed-loop benchmark evaluation",
    ],
    "source_file_sha256": manifest,
    "additional_model_inferences": 0,
    "additional_training_steps": 0,
    "additional_simulator_actions": 0,
}

blueprint = f"""# Paper 1 — September 30 Manuscript Blueprint

Status: Preliminary writing architecture, not a submitted manuscript.

## Working title

Controlled Evaluation of Reasoning–Action Faithfulness in
Stochastic Vision–Language–Action Models for Robotic Manipulation

The final manuscript title remains subject to research scope
and supervisor review.

## Proposed manuscript structure

1. Abstract — problem, experimental controls, descriptive findings,
   scope, and limitations; draft after the main sections.

2. Introduction — why observed action differences alone cannot
   establish reasoning–action faithfulness in stochastic VLA systems.

3. Related Work — VLA inference, action stochasticity, structured
   reasoning, interventions, and evaluation. Literature claims and
   citations still require individual source verification.

4. Methodology — distinguish the historical text-compiled interface
   `pi_pretrained(I, C(L,r), epsilon)` from the separately supplied
   adapter interface `h_state + Delta_phi(r)`.

5. Experimental Protocol — archived states, fixed noise, intervention
   registry, semantic versus lexical controls, tokenizer checks,
   preprocessing, and independently recorded evidence.

6. Preliminary Results A — September 26–27 prompt-based diagnostic
   results. Three seeds, five states, 15 state/seed groups, and
   165 comparison rows in the historical draft.

7. Preliminary Results B — September 28–29 adapter engineering:
   synthetic validation, real-checkpoint original-instruction baseline,
   zero-initialized adapter identity, and fixed untrained probe
   sensitivity.

8. Discussion — stochasticity, lexical-control validity, experimental
   confounding, repeatability, scope of isolated input interventions,
   and requirements for semantic action evaluation.

9. Limitations and Next Experiments — no supervised adapter training,
   no validated semantics for synthetic IDs, no generalization result,
   and no September 29 closed-loop success evaluation.

10. Conclusion — limited to supported measurement and engineering
    findings; do not assert improved causal reasoning–action faithfulness.

11. Evidence and Reproducibility — source manifests, experiment scripts,
    saved input fingerprints, verification records, and Git history.

## Research-stage separation

| Stage | Interface | Evidence status |
|---|---|---|
| Historical prompt diagnostics | `pi(I, C(L,r), epsilon)` | Measured prompt sensitivity, not a learned reasoning pathway |
| Synthetic adapter prototype | `h_state + Delta_phi(r)` | Engineering validation on synthetic inputs |
| Real-checkpoint zero adapter | Original text + separate zero delta | Exact first-action baseline preservation |
| Real-checkpoint fixed nonzero probe | Original text + synthetic categorical IDs | Controlled technical action sensitivity |
| Trained reasoning-conditioned policy | Proposed learned interface | Not yet implemented and evaluated as a trained method |

The September 28 addendum's earlier outstanding-integration status
must be read in its original date context. The September 29 addendum
documents the subsequent real-checkpoint experiments.

## Historical diagnostic values

The existing September 27 preliminary manuscript reports
a combined semantic-intervention first-action L2 mean of
0.0459959472, same-length surface-control mean of 0.0418104334,
and original paraphrase mean of 0.1201834280.

These belong to the text-compiled prompt diagnostic track.
They must not be pooled with the original-instruction adapter results.

## Independently recomputed real-checkpoint probe values

| Comparison | Normalized first-action L2 | Postprocessed first-action L2 |
|---|---:|---:|
| Adapter activation | {metrics["normalized_probe_activation_l2"]:.12f} | {metrics["postprocessed_probe_activation_l2"]:.12f} |
| One categorical ID change | {metrics["normalized_reasoning_id_change_l2"]:.12f} | {metrics["postprocessed_reasoning_id_change_l2"]:.12f} |

Eleven first-action pretrained-checkpoint inferences are recorded
across September 29's three blocks, with zero training steps
and zero simulator actions during those experiments.

## Protocol issue requiring explicit resolution

The five-field representation is `r=(q,e,rho,u,g)`. The historical
gripper-intention condition is a diagnostic intervention.
Its precise mapping to the representation and annotations must
be specified from the implemented protocol, without silently
introducing a sixth independently learned field.

## Claim boundaries

Supported: controlled first-action diagnostics, technical
adapter integration, zero-output baseline preservation,
and fixed untrained categorical-input sensitivity.

Not supported: demonstrated learning of causal reasoning,
independently validated semantics of synthetic IDs,
improved robotic task success, or broader generalization.

Earlier 25 short-horizon simulator actions are separate
infrastructure feasibility evidence, not a full benchmark.

## Evidence-map location

`outputs/day15/01_manuscript_evidence_map.json`

Historical original files are retained unchanged.
"""

write_new(
    MAP_PATH,
    json.dumps(map_data, indent=2) + "\n",
)

write_new(BLUEPRINT, blueprint)

print("Source files fingerprinted:", len(manifest))
print("Mapped research claims:", len(claims))
print("Distinct experimental tracks:", len(map_data["tracks"]))
print("Real-checkpoint inferences:", 11)
print("Additional model inference:", 0)
print("Additional adapter training:", 0)
print("Blueprint:", BLUEPRINT.relative_to(ROOT))
print("Evidence map:", MAP_PATH.relative_to(ROOT))
print("SEPTEMBER 30 MANUSCRIPT EVIDENCE MAP: PASS")
