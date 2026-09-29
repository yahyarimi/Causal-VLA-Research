"""
September 30 — Block 4: integrated preliminary manuscript.

Combines the verified methodology and results drafts without
altering their scientific text or numerical tables.

No model inference, adapter training, simulator execution, or
modification of historical manuscripts.
"""

import hashlib
import json
import re
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

BLUEPRINT = "papers/paper1/manuscript_blueprint_2026-09-30.md"
METHOD = "papers/paper1/methodology_draft_2026-09-30.md"
RESULTS = "papers/paper1/results_discussion_draft_2026-09-30.md"

METHOD_MANIFEST = (
    "outputs/day15/04_methodology_source_manifest.json"
)
RESULTS_MANIFEST = (
    "outputs/day15/07_results_source_manifest.json"
)
RESULTS_METRICS = (
    "outputs/day15/07_results_recomputed_metrics.json"
)

METHOD_VERIFICATION = (
    "outputs/day15/05_methodology_verification.txt"
)
RESULTS_VERIFICATION = (
    "outputs/day15/08_results_verification.txt"
)

DRAFT = (
    ROOT / "papers/paper1/"
    "integrated_preliminary_manuscript_2026-09-30.md"
)

MANIFEST = (
    ROOT / "outputs/day15/10_consolidation_manifest.json"
)

SOURCES = [
    BLUEPRINT,
    METHOD,
    RESULTS,
    METHOD_MANIFEST,
    RESULTS_MANIFEST,
    RESULTS_METRICS,
    METHOD_VERIFICATION,
    RESULTS_VERIFICATION,
]

START_METHOD = "<!-- VERIFIED METHODOLOGY START -->\n"
END_METHOD = "<!-- VERIFIED METHODOLOGY END -->\n"

START_RESULTS = "<!-- VERIFIED RESULTS START -->\n"
END_RESULTS = "<!-- VERIFIED RESULTS END -->\n"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read(relative):
    return (ROOT / relative).read_text(encoding="utf-8")


def read_json(relative):
    return json.loads(read(relative))


def digest_bytes(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    return digest_bytes(path.read_bytes())


def digest_text(value):
    return digest_bytes(value.encode("utf-8"))


def verify_previous_manifest(relative, expected_count):
    document = read_json(relative)
    sources = document["source_file_sha256"]

    require(
        len(sources) == expected_count,
        "Unexpected earlier manifest count: " + relative,
    )

    for name, expected in sources.items():
        require(
            digest(ROOT / name) == expected,
            "Historical source fingerprint mismatch: " + name,
        )

    print(
        "PASS previous source manifest:",
        relative,
        f"({expected_count}/{expected_count})",
    )


def source_section(relative):
    original = read(relative)
    lines = original.splitlines()

    require(
        lines and lines[0].startswith("# "),
        "Unexpected source document heading: " + relative,
    )

    body = "\n".join(lines[1:]).strip()

    require(
        len(body) > 3000,
        "Source manuscript section is unexpectedly short: " + relative,
    )

    # Embed the entire previously verified source body, shifting its
    # heading levels down one level under the integrated Part heading.
    # Numerical tables and paragraphs are not rewritten.
    transformed = re.sub(
        r"^(#{2,5})(?=\s)",
        lambda match: "#" + match.group(1),
        body,
        flags=re.MULTILINE,
    )

    return transformed.rstrip() + "\n"


def working_title_from_blueprint():
    blueprint = read(BLUEPRINT)

    require(
        blueprint.count("## Working title") == 1,
        "Manuscript blueprint title section differs",
    )

    section = blueprint.split("## Working title", 1)[1]
    section = section.split("\n## ", 1)[0]

    options = [
        line.strip()
        for line in section.splitlines()
        if line.strip()
    ]

    require(
        options and len(options[0]) <= 500,
        "Working title is missing or unexpectedly long",
    )

    return options[0]


def save_new(path, content):
    require(
        not path.exists(),
        "Refusing to overwrite an existing research artifact: "
        + str(path),
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


print("=" * 76)
print("SEPTEMBER 30 — BLOCK 4 INTEGRATED MANUSCRIPT GENERATION")
print("=" * 76)

branch = subprocess.check_output(
    ["git", "branch", "--show-current"],
    cwd=ROOT,
    text=True,
).strip()

head = subprocess.check_output(
    ["git", "rev-parse", "--short", "HEAD"],
    cwd=ROOT,
    text=True,
).strip()

status_output = subprocess.check_output(
    [
        "git", "status", "--porcelain",
        "--untracked-files=all", "-z",
    ],
    cwd=ROOT,
    text=True,
)

status_entries = {
    entry
    for entry in status_output.split("\0")
    if entry
}

allowed_bootstrap_entries = {
    "?? experiments/day15/10_generate_integrated_manuscript.py",
    "?? outputs/day15/10_consolidation_generation.txt",
    "?? outputs/day15/10_consolidation_generation_initial_failure.txt",
}

require(branch == "main", "Expected main branch")
require(head == "0500841", "Unexpected Block 3 Git checkpoint")

require(
    status_entries <= allowed_bootstrap_entries,
    "Unexpected repository changes before Block 4 generation: "
    + repr(sorted(status_entries - allowed_bootstrap_entries)),
)

require(
    not DRAFT.exists() and not MANIFEST.exists(),
    "Block 4 consolidation outputs already exist",
)

for name in SOURCES:
    require((ROOT / name).is_file(), "Missing source: " + name)

verify_previous_manifest(METHOD_MANIFEST, 17)
verify_previous_manifest(RESULTS_MANIFEST, 12)

require(
    "SEPTEMBER 30 BLOCK 2 INDEPENDENT VERIFICATION: PASS"
    in read(METHOD_VERIFICATION),
    "Block 2 verification record is incomplete",
)

require(
    "SEPTEMBER 30 BLOCK 3 INDEPENDENT VERIFICATION: PASS"
    in read(RESULTS_VERIFICATION),
    "Block 3 verification record is incomplete",
)

metrics = read_json(RESULTS_METRICS)
result_manifest = read_json(RESULTS_MANIFEST)

require(
    digest(ROOT / RESULTS_METRICS)
    == result_manifest["metrics_sha256"],
    "Verified Block 3 metrics changed",
)

require(
    metrics["schema_version"]
    == "day15_block3_recomputed_results_v1",
    "Unexpected results-metrics schema",
)

historical = metrics["historical"]
real = metrics["real_checkpoint"]
controls = historical["control_sensitivity"]

require(
    historical["paired_groups"] == 15
    and historical["comparison_rows"] == 165,
    "Historical experiment scope changed",
)

require(
    real["first_action_inferences"] == 11
    and real["probe_trained"] is False
    and real["semantic_validity_established"] is False,
    "Adapter experimental interpretation changed",
)

require(
    real["adapter_training_steps"] == 0
    and real["simulator_actions"] == 0,
    "Additional research execution incorrectly recorded",
)

overall = historical["overall"]
three = controls["three_controls"]
two = controls["filtered_two_controls"]
action = real["measurements"]

require(
    three["positive_count"] == 0
    and three["negative_count"] == 15
    and two["positive_count"] == 14
    and two["negative_count"] == 1,
    "Lexical-control comparison counts differ",
)

method_body = source_section(METHOD)
results_body = source_section(RESULTS)
working_title = working_title_from_blueprint()

opening = f"""# Paper 1 — Integrated Preliminary Manuscript

**Working title from the September 30 blueprint:** {working_title}

**Research stage:** Preliminary, evidence-verified working manuscript.

**Prepared:** September 30, 2026.

**Thesis:** Improving Causal Reasoning–Action Faithfulness in
Vision–Language–Action Models for Robotic Manipulation.

This document integrates the separately verified September 30
methodology and results drafts. It is not a submitted paper and
does not claim a completed learned-adapter performance evaluation.

## Abstract

We investigate controlled action sensitivity in a pretrained
Vision–Language–Action policy and the technical feasibility of
separately supplied structured conditioning.

A historical prompt-based diagnostic uses five archived initial
states from one LIBERO task, three sampling-noise seeds, and
eleven paired comparison conditions per state/seed group,
producing 165 first-action comparison records.

The combined semantic-intervention first-action L2 mean is
{overall['semantic_mean']:.10f}, compared with
{overall['matched_surface_mean']:.10f} for same-length
lexical controls. The descriptive ordering changes across
noise seeds.

An expected-state translation comparison changes from
{three['mean']:+.10f} using three lexical controls to
{two['mean']:+.10f} after excluding the potentially
meaning-changing phrase 'ready gripping'. The comparison
therefore depends on control selection.

A separate experiment integrates an additive five-field
conditioning adapter with the actual pretrained SmolVLA
checkpoint while keeping the original instruction unchanged.
The zero adapter exactly preserves the original first action.

The fixed, untrained nonzero probe produces normalized
first-action L2 differences of
{action['normalized_probe_activation_l2']:.12f} under
adapter activation and
{action['normalized_reasoning_id_change_l2']:.12f} under
a single categorical-input change.

These findings establish controlled action sensitivity and
technical conditioning-pathway feasibility under the recorded
conditions. They do not establish learned causal faithfulness,
independently validated synthetic-ID semantics, or improved
closed-loop task success.

## 1. Introduction and research scope

The thesis investigates alignment among language instructions,
visual observations, intermediate reasoning, and robot action
generation.

At the present research stage, we distinguish diagnostic
sensitivity from demonstrated reasoning–action faithfulness.

The implemented reasoning state has five components:

`r_t = (q_t, e_t, rho_t, u_t, g_t)`.

The historical gripper-intention diagnostic changes the existing
`u_t` action-intention field. It does not introduce a sixth
independently learned reasoning field.

The present research contains distinct interfaces and evidence
types, which are not numerically pooled.

## 2. Experimental pathways and evidence boundaries

| Evidence pathway | Tested interface | Supported observation |
|---|---|---|
| Historical prompt diagnostics | Reasoning compiled into task text | Paired first-action sensitivity under fixed noise |
| Real-checkpoint zero adapter | Original task text plus zero additive conditioning | Exact preservation of the reference first action |
| Real-checkpoint frozen probe | Original task text plus an untrained categorical adapter | Controlled first-action prediction sensitivity |
| Earlier simulator feasibility | Genuine pretrained-policy simulator execution | Short-horizon execution feasibility, not benchmark success |
| Trained reasoning-conditioned method | Planned learned pathway | Not yet trained or evaluated |

The 165 historical comparison rows comprise 15 repeated
state/seed groups, not 165 independent robotic trials.

The separate September 29 checkpoint investigation records
eleven first-action pretrained-model inferences using one
archived observation and one archived noise tensor, with
zero adapter-training steps and zero simulator actions.

Earlier records of 25 short-horizon simulator actions are
separate engineering evidence and are not pooled with
the offline comparisons.

## 3. Verified methodology and experimental protocol

The following methodology is included from the independently
verified Block 2 draft, retaining its scientific statements,
numbers, and tables while shifting heading levels to fit
the combined manuscript.

"""

between = """
## 4. Verified results and scientific discussion

The following results and discussion are included from the
independently verified Block 3 draft. Numerical tables remain
in their original verified form.

"""

conclusion = """## 5. Integrated interpretation

The historical prompt results provide a controlled diagnostic
of first-action sensitivity but do not establish a stable
semantic-versus-lexical separation across the three tested
noise seeds.

The expected-state result is sensitive to the selection of
nominal lexical controls. Token-length matching alone does
not establish meaning preservation.

The real-checkpoint zero-adapter identity and frozen-probe
tests provide technical validation of a separately supplied
conditioning pathway. They do not establish learned,
semantically validated causal reasoning–action faithfulness.

The historical prompt, original-instruction adapter, and
earlier simulator evidence are distinct experiments.
They must not be treated as one benchmark comparison.

## 6. Outstanding work and midterm-readiness status

The preliminary manuscript architecture, methodology,
results, scientific discussion, evidence manifests, and
independent verification records have been prepared.

The next research phase still requires semantic annotation
review, a prespecified adapter-training objective,
leakage-safe data partitions, a parameter-update contract,
held-out evaluation, directionally validated interventions,
and separate closed-loop robot-task evaluation.

No trained-adapter improvement, held-out generalization,
or benchmark task-success result is claimed.

The supervisor-facing October 1 midterm evidence snapshot
is a preparation record. This manuscript does not imply
that the October 1 review has already occurred.

## 7. Reproducibility and document provenance

Verified methodology source:
`papers/paper1/methodology_draft_2026-09-30.md`

Verified results source:
`papers/paper1/results_discussion_draft_2026-09-30.md`

Machine-readable results:
`outputs/day15/07_results_recomputed_metrics.json`

Independent source-section verification:
`outputs/day15/05_methodology_verification.txt`
and `outputs/day15/08_results_verification.txt`

Consolidation manifest:
`outputs/day15/10_consolidation_manifest.json`

The historical source drafts are preserved unchanged.
"""

integrated = (
    opening
    + START_METHOD
    + method_body
    + END_METHOD
    + "\n"
    + between
    + START_RESULTS
    + results_body
    + END_RESULTS
    + "\n"
    + conclusion
)

require(
    integrated.count(START_METHOD) == 1
    and integrated.count(END_METHOD) == 1
    and integrated.count(START_RESULTS) == 1
    and integrated.count(END_RESULTS) == 1,
    "Integrated source-section markers are incomplete",
)

manifest = {
    "schema_version": "day15_block4_integrated_manuscript_v1",
    "date": "2026-09-30",
    "block": 4,
    "starting_commit": head,
    "integrated_manuscript_path": str(DRAFT.relative_to(ROOT)),
    "source_file_sha256": {
        name: digest(ROOT / name) for name in SOURCES
    },
    "embedded_methodology_sha256": digest_text(method_body),
    "embedded_results_sha256": digest_text(results_body),
    "integrated_manuscript_sha256": digest_text(integrated),
    "historical_comparison_rows": 165,
    "historical_paired_state_seed_groups": 15,
    "real_checkpoint_first_action_inferences": 11,
    "additional_model_inferences": 0,
    "additional_adapter_training_steps": 0,
    "additional_simulator_actions": 0,
}

save_new(DRAFT, integrated)
save_new(MANIFEST, json.dumps(manifest, indent=2) + "\n")

require(
    digest(DRAFT) == manifest["integrated_manuscript_sha256"],
    "Integrated manuscript output digest mismatch",
)

print("Historical source manifests: 17/17 and 12/12 PASS")
print("Consolidation source fingerprints:", len(SOURCES))
print("Embedded methodology: complete verified source body")
print("Embedded results: complete verified source body")
print("Historical paired comparison rows: 165")
print("Recorded real-checkpoint first-action inferences: 11")
print("Additional inference/training/simulator actions: 0")
print("Integrated manuscript:", DRAFT.relative_to(ROOT))
print("Consolidation manifest:", MANIFEST.relative_to(ROOT))
print("SEPTEMBER 30 BLOCK 4 CONSOLIDATION GENERATION: PASS")
