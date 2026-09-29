"""
September 30 — Block 4 independent cross-section review.

Verifies that the integrated manuscript faithfully embeds the
previously verified methodology and results, reproduces essential
numerical evidence, and preserves scientific claim boundaries.

Negative tests modify in-memory copies only.
No inference, training, simulation, or historical-file modification.
"""

import copy
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]

DRAFT_PATH = ROOT / (
    "papers/paper1/"
    "integrated_preliminary_manuscript_2026-09-30.md"
)

MANIFEST_PATH = ROOT / "outputs/day15/10_consolidation_manifest.json"

METHOD_PATH = "papers/paper1/methodology_draft_2026-09-30.md"
RESULTS_PATH = "papers/paper1/results_discussion_draft_2026-09-30.md"

METHOD_MANIFEST = (
    "outputs/day15/04_methodology_source_manifest.json"
)

RESULTS_MANIFEST = (
    "outputs/day15/07_results_source_manifest.json"
)

METRICS_PATH = "outputs/day15/07_results_recomputed_metrics.json"

EXPECTED_SOURCES = {
    "papers/paper1/manuscript_blueprint_2026-09-30.md",
    METHOD_PATH,
    RESULTS_PATH,
    METHOD_MANIFEST,
    RESULTS_MANIFEST,
    METRICS_PATH,
    "outputs/day15/05_methodology_verification.txt",
    "outputs/day15/08_results_verification.txt",
}

START_METHOD = "<!-- VERIFIED METHODOLOGY START -->\n"
END_METHOD = "<!-- VERIFIED METHODOLOGY END -->\n"

START_RESULTS = "<!-- VERIFIED RESULTS START -->\n"
END_RESULTS = "<!-- VERIFIED RESULTS END -->\n"

SEMANTIC = {
    "target_entity_swap",
    "spatial_relation_reversal",
    "action_intention_reversal",
    "gripper_intention_change",
    "expected_state_change",
}

SURFACE = {
    "surface_q_advance",
    "surface_u_advance_gripper_open",
    "surface_g_prepared_grasp",
    "surface_g_ready_gripping",
    "surface_g_grasp_ready",
}

G_ALL = (
    "surface_g_prepared_grasp",
    "surface_g_ready_gripping",
    "surface_g_grasp_ready",
)

G_FILTERED = (
    "surface_g_prepared_grasp",
    "surface_g_grasp_ready",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(relative):
    return (ROOT / relative).read_text(encoding="utf-8")


def read_json(relative):
    return json.loads(read(relative))


def sha256_bytes(value):
    return hashlib.sha256(value).hexdigest()


def sha256_text(value):
    return sha256_bytes(value.encode("utf-8"))


def sha256_file(relative):
    return sha256_bytes((ROOT / relative).read_bytes())


def average(values):
    items = list(values)
    require(bool(items), "Empty numerical evidence group")
    return float(np.mean(np.asarray(items, dtype=np.float64)))


def close(actual, expected, label, tolerance=1e-9):
    require(
        math.isclose(
            float(actual),
            float(expected),
            abs_tol=tolerance,
            rel_tol=0.0,
        ),
        f"{label}: recomputed={actual}; recorded={expected}",
    )


def normalize(text):
    return " ".join(text.split())


def expected_embedding(relative):
    source = read(relative)
    lines = source.splitlines()

    require(
        lines and lines[0].startswith("# "),
        "Unexpected original source heading: " + relative,
    )

    body = "\n".join(lines[1:]).strip()

    return re.sub(
        r"^(#{2,5})(?=\s)",
        lambda match: "#" + match.group(1),
        body,
        flags=re.MULTILINE,
    ).rstrip() + "\n"


def extract_section(document, opening, closing):
    require(
        document.count(opening) == 1,
        "Missing or duplicated section start marker",
    )
    require(
        document.count(closing) == 1,
        "Missing or duplicated section end marker",
    )

    start = document.index(opening) + len(opening)
    end = document.index(closing)

    require(start < end, "Embedded section marker order is invalid")

    return document[start:end]


def replacement_once(document, original, replacement):
    pattern = r"\s+".join(
        re.escape(part) for part in original.split()
    )
    matches = list(re.finditer(pattern, document))

    require(
        len(matches) == 1,
        "Negative-test target missing or duplicated: " + original,
    )

    match = matches[0]

    return (
        document[:match.start()]
        + replacement
        + document[match.end():]
    )


def mutated_document(original, before, after):
    value = replacement_once(original, before, after)
    require(value != original, "Negative-test mutation did not apply")
    return value


def with_updated_digest(original_manifest, changed_document):
    updated = copy.deepcopy(original_manifest)
    updated["integrated_manuscript_sha256"] = sha256_text(
        changed_document
    )
    return updated


# ---------------------------------------------------------
# Load source evidence independently of the generation code.
# ---------------------------------------------------------

manifest = json.loads(
    MANIFEST_PATH.read_text(encoding="utf-8")
)

document = DRAFT_PATH.read_text(encoding="utf-8")

method_manifest = read_json(METHOD_MANIFEST)
results_manifest = read_json(RESULTS_MANIFEST)
metrics = read_json(METRICS_PATH)

historical = read_json(
    "outputs/day12/03_multiseed_verified_aggregate.json"
)

sensitivity = read_json(
    "outputs/day12/06_field_control_sensitivity.json"
)

probe = read_json(
    "outputs/day14/06_real_fixed_probe_inference.json"
)

audit = read_json(
    "outputs/day14/08_crossblock_evidence_audit.json"
)


# ---------------------------------------------------------
# Independent numerical calculation from archived records.
# ---------------------------------------------------------

groups = defaultdict(dict)
semantic_values = []
surface_values = []
original_paraphrase_values = []

require(
    len(historical["comparison_rows"]) == 165,
    "Original historical archive does not have 165 rows",
)

for row in historical["comparison_rows"]:
    seed = int(row["seed"])
    state = int(row["state_id"])
    name = row["condition_id"]

    require(
        seed in (20260924, 20260925, 20260926)
        and state in range(5),
        "Unexpected historical group",
    )

    require(
        name not in groups[(seed, state)],
        "Duplicated historical condition",
    )

    vector = np.asarray(row["action_difference"], dtype=np.float64)

    require(
        vector.shape == (7,) and np.isfinite(vector).all(),
        "Invalid historical action vector",
    )

    action_l2 = float(np.linalg.norm(vector))
    translation_l2 = float(np.linalg.norm(vector[:3]))

    close(action_l2, row["action_l2"], "Original action L2")
    close(
        translation_l2,
        row["translation_l2"],
        "Original translation L2",
    )

    groups[(seed, state)][name] = {
        "action_l2": action_l2,
        "translation_l2": translation_l2,
    }

    if name in SEMANTIC:
        semantic_values.append(action_l2)
    elif name in SURFACE:
        surface_values.append(action_l2)
    elif name == "subtask_paraphrase_control":
        original_paraphrase_values.append(action_l2)
    else:
        raise ValueError("Unexpected archived comparison condition")

require(
    len(groups) == 15
    and len(semantic_values) == 75
    and len(surface_values) == 75
    and len(original_paraphrase_values) == 15,
    "Historical comparison denominators differ",
)

expected_overall = {
    "semantic_mean": average(semantic_values),
    "matched_surface_mean": average(surface_values),
    "original_paraphrase_mean": average(original_paraphrase_values),
}

expected_overall["semantic_minus_surface"] = (
    expected_overall["semantic_mean"]
    - expected_overall["matched_surface_mean"]
)

all_differences = []
filtered_differences = []

for _, conditions in sorted(groups.items()):
    expected_state = conditions[
        "expected_state_change"
    ]["translation_l2"]

    all_control_mean = average(
        conditions[name]["translation_l2"] for name in G_ALL
    )

    filtered_control_mean = average(
        conditions[name]["translation_l2"] for name in G_FILTERED
    )

    all_differences.append(expected_state - all_control_mean)
    filtered_differences.append(
        expected_state - filtered_control_mean
    )

expected_three = average(all_differences)
expected_two = average(filtered_differences)

require(
    sum(value > 0 for value in all_differences) == 0
    and sum(value < 0 for value in all_differences) == 15
    and sum(value > 0 for value in filtered_differences) == 14
    and sum(value < 0 for value in filtered_differences) == 1,
    "Original lexical-control paired-sign counts differ",
)


def checkpoint_vector(record, field):
    value = np.asarray(record[field], dtype=np.float32)

    require(
        value.shape == (7,) and np.isfinite(value).all(),
        "Invalid checkpoint first-action vector",
    )

    return value.astype(np.float64)


def checkpoint_distance(left, right, field):
    return float(
        np.linalg.norm(
            checkpoint_vector(left, field)
            - checkpoint_vector(right, field)
        )
    )


require(
    len(probe["records"]) == 6,
    "Original frozen-probe record count differs",
)

baseline, zero, probe_a, probe_b, repeat_a, restored = (
    probe["records"]
)

expected_action = {
    "normalized_probe_activation_l2": checkpoint_distance(
        probe_a, baseline, "normalized_first_action"
    ),
    "normalized_reasoning_id_change_l2": checkpoint_distance(
        probe_b, probe_a, "normalized_first_action"
    ),
    "postprocessed_probe_activation_l2": checkpoint_distance(
        probe_a, baseline, "postprocessed_first_action"
    ),
    "postprocessed_reasoning_id_change_l2": checkpoint_distance(
        probe_b, probe_a, "postprocessed_first_action"
    ),
}


def validate(candidate_manifest, candidate_document):

    # A. Source and output provenance.

    require(
        candidate_manifest["schema_version"]
        == "day15_block4_integrated_manuscript_v1",
        "Incorrect consolidation-manifest schema",
    )

    require(
        candidate_manifest["starting_commit"] == "0500841"
        and candidate_manifest["date"] == "2026-09-30"
        and candidate_manifest["block"] == 4,
        "Incorrect consolidation checkpoint provenance",
    )

    require(
        candidate_manifest["integrated_manuscript_path"]
        == (
            "papers/paper1/"
            "integrated_preliminary_manuscript_2026-09-30.md"
        ),
        "Incorrect integrated-manuscript destination",
    )

    sources = candidate_manifest["source_file_sha256"]

    require(
        set(sources) == EXPECTED_SOURCES,
        "Unexpected or missing consolidation source",
    )

    for relative, expected_hash in sources.items():
        require(
            sha256_file(relative) == expected_hash,
            "Consolidation source fingerprint mismatch: " + relative,
        )

    for previous, count in (
        (method_manifest, 17),
        (results_manifest, 12),
    ):
        source_hashes = previous["source_file_sha256"]

        require(
            len(source_hashes) == count,
            "Earlier research source manifest has wrong length",
        )

        for relative, expected_hash in source_hashes.items():
            require(
                sha256_file(relative) == expected_hash,
                "Earlier source fingerprint mismatch: " + relative,
            )

    require(
        sha256_file(METRICS_PATH)
        == results_manifest["metrics_sha256"],
        "Previously verified numerical evidence has changed",
    )

    require(
        candidate_manifest["integrated_manuscript_sha256"]
        == sha256_text(candidate_document),
        "Integrated manuscript fingerprint mismatch",
    )

    # B. Complete, exact embedding of both verified source bodies.

    methodology = extract_section(
        candidate_document,
        START_METHOD,
        END_METHOD,
    )

    results = extract_section(
        candidate_document,
        START_RESULTS,
        END_RESULTS,
    )

    require(
        methodology == expected_embedding(METHOD_PATH),
        "Embedded methodology differs from its verified source",
    )

    require(
        results == expected_embedding(RESULTS_PATH),
        "Embedded results differ from their verified source",
    )

    require(
        sha256_text(methodology)
        == candidate_manifest["embedded_methodology_sha256"],
        "Embedded methodology fingerprint mismatch",
    )

    require(
        sha256_text(results)
        == candidate_manifest["embedded_results_sha256"],
        "Embedded results fingerprint mismatch",
    )

    # C. Integrated headings and section order.

    headings = (
        "# Paper 1 — Integrated Preliminary Manuscript",
        "## Abstract",
        "## 1. Introduction and research scope",
        "## 2. Experimental pathways and evidence boundaries",
        "## 3. Verified methodology and experimental protocol",
        "## 4. Verified results and scientific discussion",
        "## 5. Integrated interpretation",
        "## 6. Outstanding work and midterm-readiness status",
        "## 7. Reproducibility and document provenance",
    )

    locations = []

    for heading in headings:
        matches = [
            match.start()
            for match in re.finditer(
                r"(?m)^" + re.escape(heading) + r"$",
                candidate_document,
            )
        ]

        require(
            len(matches) == 1,
            "Missing or repeated top-level section: " + heading,
        )

        locations.append(matches[0])

    require(
        locations == sorted(locations),
        "Integrated section ordering is incorrect",
    )

    # D. Independently reconstructed results and manuscript abstract.

    h = metrics["historical"]
    real = metrics["real_checkpoint"]

    require(
        (
            h["state_count"],
            h["seed_count"],
            h["paired_groups"],
            h["comparison_rows"],
        ) == (5, 3, 15, 165),
        "Incorrect historical experiment population",
    )

    for name, expected in expected_overall.items():
        close(
            h["overall"][name],
            expected,
            "Verified historical combined metric: " + name,
        )

    close(
        h["control_sensitivity"]["three_controls"]["mean"],
        expected_three,
        "Verified three-control result",
    )

    close(
        h["control_sensitivity"]["filtered_two_controls"]["mean"],
        expected_two,
        "Verified filtered two-control result",
    )

    for name, expected in expected_action.items():
        close(
            real["measurements"][name],
            expected,
            "Verified checkpoint measurement: " + name,
            tolerance=1e-12,
        )

        close(
            audit["sensitivity_measurements"][name],
            expected,
            "Original checkpoint audit measurement: " + name,
            tolerance=1e-12,
        )

    require(
        candidate_manifest["historical_comparison_rows"] == 165
        and candidate_manifest["historical_paired_state_seed_groups"] == 15
        and candidate_manifest["real_checkpoint_first_action_inferences"]
        == 11,
        "Incorrect integrated-manuscript evidence counts",
    )

    require(
        candidate_manifest["additional_model_inferences"] == 0
        and candidate_manifest["additional_adapter_training_steps"] == 0
        and candidate_manifest["additional_simulator_actions"] == 0,
        "Unsupported Block 4 experimental execution",
    )

    prose = normalize(candidate_document)

    abstract_claims = (
        "The combined semantic-intervention first-action L2 mean is "
        f"{expected_overall['semantic_mean']:.10f}, compared with "
        f"{expected_overall['matched_surface_mean']:.10f} "
        "for same-length lexical controls.",
        "An expected-state translation comparison changes from "
        f"{expected_three:+.10f} using three lexical controls to "
        f"{expected_two:+.10f} after excluding the potentially "
        "meaning-changing phrase 'ready gripping'.",
        "The fixed, untrained nonzero probe produces normalized "
        "first-action L2 differences of "
        f"{expected_action['normalized_probe_activation_l2']:.12f} "
        "under adapter activation and "
        f"{expected_action['normalized_reasoning_id_change_l2']:.12f} "
        "under a single categorical-input change.",
    )

    for claim in abstract_claims:
        require(
            claim in prose,
            "Missing or altered independently checked abstract measurement: "
            + claim,
        )

    # E. Cross-section scientific validity and dated progress.

    required_statements = (
        "The historical gripper-intention diagnostic changes the "
        "existing `u_t` action-intention field. It does not introduce "
        "a sixth independently learned reasoning field.",
        "The 165 historical comparison rows comprise 15 repeated "
        "state/seed groups, not 165 independent robotic trials.",
        "Earlier records of 25 short-horizon simulator actions are "
        "separate engineering evidence and are not pooled with "
        "the offline comparisons.",
        "The fixed, untrained nonzero probe produces normalized",
        "These findings establish controlled action sensitivity "
        "and technical conditioning-pathway feasibility under "
        "the recorded conditions. They do not establish learned "
        "causal faithfulness, independently validated synthetic-ID "
        "semantics, or improved closed-loop task success.",
        "The historical prompt, original-instruction adapter, "
        "and earlier simulator evidence are distinct experiments. "
        "They must not be treated as one benchmark comparison.",
        "No trained-adapter improvement, held-out generalization, "
        "or benchmark task-success result is claimed.",
        "This manuscript does not imply that the October 1 "
        "review has already occurred.",
        "The historical source drafts are preserved unchanged.",
    )

    for statement in required_statements:
        require(
            statement in prose,
            "Missing integrated scientific or historical boundary: "
            + statement,
        )

    # F. The previous independent verifications remain affirmative.

    require(
        "SEPTEMBER 30 BLOCK 2 INDEPENDENT VERIFICATION: PASS"
        in read("outputs/day15/05_methodology_verification.txt"),
        "Prior methodology verification is incomplete",
    )

    require(
        "SEPTEMBER 30 BLOCK 3 INDEPENDENT VERIFICATION: PASS"
        in read("outputs/day15/08_results_verification.txt"),
        "Prior results verification is incomplete",
    )


def reject(label, candidate_manifest, candidate_document):
    try:
        validate(candidate_manifest, candidate_document)
    except ValueError as error:
        print(f"PASS rejected {label}: {error}")
        return

    raise AssertionError(
        "Invalid consolidated artifact was accepted: " + label
    )


def reject_prose_edit(label, before, after):
    changed = mutated_document(document, before, after)

    # Recompute the outer checksum so the negative test must also
    # survive the stronger content and scientific checks.
    changed_manifest = with_updated_digest(manifest, changed)

    reject(label, changed_manifest, changed)


print("=" * 76)
print("SEPTEMBER 30 — INDEPENDENT BLOCK 4 CROSS-SECTION REVIEW")
print("=" * 76)

validate(manifest, document)

print("PASS: eight consolidation source fingerprints")
print("PASS: prior 17-source and 12-source manifest integrity")
print("PASS: complete exact methodology and results embedding")
print("PASS: integrated section hierarchy and order")
print("PASS: independently recomputed 165 historical action vectors")
print("PASS: 15 lexical-control pairs and control-selection contrast")
print("PASS: all four real-checkpoint first-action measurements")
print("PASS: abstract, experimental boundaries, and midterm timing")

# Fourteen deliberately invalid in-memory cases.

bad = copy.deepcopy(manifest)
first_source = sorted(bad["source_file_sha256"])[0]
bad["source_file_sha256"][first_source] = "0" * 64

reject("changed source fingerprint", bad, document)

bad = copy.deepcopy(manifest)
del bad["source_file_sha256"][first_source]

reject("omitted source record", bad, document)

embedded_method = extract_section(
    document, START_METHOD, END_METHOD
)

changed_method = (
    embedded_method[:100]
    + "[DELIBERATELY ALTERED METHODOLOGY]"
    + embedded_method[100:]
)

changed = document.replace(
    embedded_method, changed_method, 1
)

reject(
    "modified embedded methodology with recomputed outer hash",
    with_updated_digest(manifest, changed),
    changed,
)

embedded_results = extract_section(
    document, START_RESULTS, END_RESULTS
)

changed_results = (
    embedded_results[:100]
    + "[DELIBERATELY ALTERED RESULTS]"
    + embedded_results[100:]
)

changed = document.replace(
    embedded_results, changed_results, 1
)

reject(
    "modified embedded results with recomputed outer hash",
    with_updated_digest(manifest, changed),
    changed,
)

reject_prose_edit(
    "altered combined historical mean",
    "The combined semantic-intervention first-action L2 mean is "
    f"{expected_overall['semantic_mean']:.10f}",
    "The combined semantic-intervention first-action L2 mean is "
    "0.9999999999",
)

reject_prose_edit(
    "altered lexical-control sensitivity sign",
    "An expected-state translation comparison changes from "
    f"{expected_three:+.10f}",
    "An expected-state translation comparison changes from "
    f"{abs(expected_three):+.10f}",
)

reject_prose_edit(
    "invented independent sixth reasoning field",
    "It does not introduce a sixth independently learned reasoning field.",
    "It introduces a sixth independently learned reasoning field.",
)

reject_prose_edit(
    "merged the separate experimental tracks",
    "The historical prompt, original-instruction adapter, and "
    "earlier simulator evidence are distinct experiments. "
    "They must not be treated as one benchmark comparison.",
    "The historical prompt, original-instruction adapter, and "
    "earlier simulator evidence are one pooled benchmark comparison.",
)

reject_prose_edit(
    "incorrectly described the probe as trained",
    "The fixed, untrained nonzero probe produces normalized",
    "The fully trained nonzero probe produces normalized",
)

reject_prose_edit(
    "invented benchmark-performance improvement",
    "No trained-adapter improvement, held-out generalization, "
    "or benchmark task-success result is claimed.",
    "Improved trained-adapter performance and benchmark success "
    "have been established.",
)

reject_prose_edit(
    "incorrectly declared the October 1 review completed",
    "This manuscript does not imply that the October 1 "
    "review has already occurred.",
    "The October 1 research review has already occurred.",
)

reject_prose_edit(
    "pooled historical simulator actions with offline measurements",
    "Earlier records of 25 short-horizon simulator actions are "
    "separate engineering evidence and are not pooled with "
    "the offline comparisons.",
    "Earlier records of 25 simulator actions are counted among "
    "the offline comparison trials.",
)

bad = copy.deepcopy(manifest)
bad["additional_model_inferences"] = 100

reject("fabricated Block 4 pretrained inference", bad, document)

bad = copy.deepcopy(manifest)
bad["integrated_manuscript_sha256"] = "0" * 64

reject("incorrect integrated-document fingerprint", bad, document)

print()
print("Consolidation source fingerprints: 8/8 PASS")
print("Earlier source manifests: 17/17 and 12/12 PASS")
print("Embedded verified manuscript sections: 2/2 PASS")
print("Historical action comparisons: 165/165 PASS")
print("Lexical-control pairs: 15/15 PASS")
print("Real-checkpoint action measurements: 4/4 PASS")
print("Independent cross-section negative tests: 14/14 PASS")
print("Additional model inferences: 0")
print("Additional training steps: 0")
print("Additional simulator actions: 0")
print("SEPTEMBER 30 BLOCK 4 INDEPENDENT REVIEW: PASS")
