"""
September 30 — Block 2 research documentation.

Creates the methodology interpretation note and appends the
verified findings to the daily research report and claim ledger.

Historical source files and earlier checkpoint manifests
remain unchanged.
"""

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

MANIFEST = (
    ROOT / "outputs/day15/04_methodology_source_manifest.json"
)

VERIFICATION_LOG = (
    ROOT / "outputs/day15/05_methodology_verification.txt"
)

INITIAL_FAILURE_LOG = (
    ROOT / "outputs/day15/05_methodology_verification_initial_failure.txt"
)

DRAFT = ROOT / "papers/paper1/methodology_draft_2026-09-30.md"

NOTE = ROOT / "notes/day15_block2_methodology_interpretation.md"

DAILY = ROOT / "reports/daily/2026-09-30.md"

LEDGER = ROOT / "notes/paper1/claim_evidence_ledger.md"

DAILY_HEADING = (
    "## Block 2 — Methodology and Experimental Protocol"
)

LEDGER_HEADING = (
    "## September 30 — Verified Paper 1 Methodology Draft"
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256_file(path):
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
    require(path.is_file(), "Expected living document missing: " + str(path))

    existing = path.read_text(encoding="utf-8")

    count = existing.count(heading)

    require(
        count <= 1,
        "Duplicate documentation heading: " + heading,
    )

    if count == 1:
        require(
            section.strip() in existing,
            "Previously recorded section differs: " + str(path),
        )
        print("Already recorded:", path.relative_to(ROOT))
        return

    updated = existing.rstrip() + "\n\n" + section.strip() + "\n"

    atomic_write(path, updated)
    print("Updated:", path.relative_to(ROOT))


verification = VERIFICATION_LOG.read_text(encoding="utf-8")

require(
    "SEPTEMBER 30 BLOCK 2 INDEPENDENT VERIFICATION: PASS"
    in verification,
    "Block 2 independent verification is not complete",
)

require(
    "Independent methodology negative tests: 10/10 PASS"
    in verification,
    "Independent negative-test record is incomplete",
)

require(
    "Historical source fingerprints: 17/17 PASS"
    in verification,
    "Source verification record is incomplete",
)

require(
    INITIAL_FAILURE_LOG.is_file(),
    "The initial failed-verifier log was not preserved",
)

initial_failure = INITIAL_FAILURE_LOG.read_text(encoding="utf-8")

require(
    "Negative-test target missing or duplicated"
    in initial_failure,
    "Preserved initial failure is not the expected verifier issue",
)

manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))

require(
    manifest["schema_version"]
    == "day15_block2_methodology_sources_v1",
    "Unexpected methodology source-manifest schema",
)

require(
    len(manifest["source_file_sha256"]) == 17,
    "Incomplete methodology source manifest",
)

require(DRAFT.is_file(), "Methodology manuscript is missing")

for relative_path, fingerprint in manifest["source_file_sha256"].items():
    require(
        sha256_file(ROOT / relative_path) == fingerprint,
        "Source changed after methodology verification: "
        + relative_path,
    )

note = """# Day 15 — Block 2: Methodology and Experimental Protocol

Date: September 30, 2026

## Objective

Prepare a preliminary manuscript-quality methodology section
based on the implemented source code, historical diagnostics,
and verified real-checkpoint evidence.

## Research work completed

Created the methodology draft and a manifest containing the
SHA-256 fingerprints of 17 supporting source files.

Documented two distinct experimental pathways:

1. Historical reasoning-conditioned task-text compilation.
2. Separately supplied five-field adapter conditioning.

The historical prompt experiments cover five initial states,
three sampling-noise seeds, 15 state/seed groups, and 165
intervention/control comparison rows.

The September 29 real-checkpoint experiments record eleven
first-action inferences, with no adapter training or simulator
actions during those experiments.

## Resolved representation detail

The implemented state contains exactly five reasoning fields:

    r_t = (q_t, e_t, rho_t, u_t, g_t)

Gripper intention is represented within u_t.

The factual compact expression is 'approach gripper open'.
The gripper-intention intervention changes it to
'approach gripper closed', whereas action-intention reversal
changes it to 'move away gripper open'.

Both interventions replace the u_t ReasoningValue. Neither
introduces a sixth independent reasoning field.

## Implemented adapter

Five independent embedding tables produce 16 dimensions per
field. Their 80-dimensional concatenation passes through
LayerNorm, a linear layer, SiLU, and a final linear projection
into the tested checkpoint's 960-dimensional state-conditioning
representation.

The final projection is initialized to zero. The integration
uses a temporary state-projection forward hook with guaranteed
cleanup upon exiting its context manager.

The later fixed nonzero probe is deterministic and untrained.
Its synthetic categorical IDs have not undergone independent
semantic validation.

## Independent verification

Seventeen source fingerprints passed.

The independently verified implementation checks covered the
five-field representation, intervention mapping, adapter
architecture, experimental scope, frozen probe, first-action
measurements, and manuscript scientific limitations.

All ten deliberate in-memory rejection tests passed.

An initial verifier failure arose from an overly literal
Markdown whitespace-matching helper. The verifier was
corrected without changing the methodology manuscript or
underlying evidence, and the original failure log was preserved.

## Scientific boundaries

Prediction differences are not proof of physically appropriate
action direction or improved causal reasoning-action faithfulness.

No supervised adapter training, held-out learned-model
improvement, or full benchmark success is claimed.

The 25 earlier short-horizon simulator actions remain separate
infrastructure feasibility evidence.

## Evidence

- papers/paper1/methodology_draft_2026-09-30.md
- outputs/day15/04_methodology_source_manifest.json
- outputs/day15/04_methodology_generation.txt
- outputs/day15/05_methodology_verification.txt
- outputs/day15/05_methodology_verification_initial_failure.txt

## Next stage

Block 3 will consolidate the results and scientific discussion.
Historical prompt sensitivity, adapter engineering validation,
and outstanding training experiments must remain distinguishable.
"""

daily_section = f"""{DAILY_HEADING}

- Produced the preliminary Paper 1 methodology and experimental
  protocol draft.
- Fingerprinted 17 supporting research and implementation sources.
- Confirmed the five-field reasoning representation and documented
  gripper intention as an intervention on the existing `u_t` field.
- Documented the historical text-compiled prompt protocol separately
  from the September 29 additive adapter-conditioning protocol.
- Verified the implemented 16-dimensional embeddings, 80-dimensional
  concatenation, 960-dimensional output, zero initialization, and
  temporary state-projection integration.
- Independently recalculated the archived action differences.
- Passed 10/10 independent negative/rejection tests.
- Preserved the initial verifier debugging failure and corrected
  its whitespace-matching logic without changing scientific evidence.
- No new pretrained inference, adapter training, or simulator actions.
- Block 2 documentation completed. Final Git checkpoint is required
  before advancing to Block 3.
"""

ledger_section = f"""{LEDGER_HEADING}

**Status:** Preliminary, independently verified methodology draft;
not a submitted publication or demonstrated trained-model improvement.

Evidence:

- `papers/paper1/methodology_draft_2026-09-30.md`
- `outputs/day15/04_methodology_source_manifest.json`
- `outputs/day15/05_methodology_verification.txt`

The methodology preserves the distinction between historical
reasoning-compiled prompt diagnostics and separately supplied
adapter-conditioning experiments.

The historical `gripper_intention_change` condition edits `u_t`;
it is not a sixth reasoning field.

The adapter's technical integration, zero-output identity, and
frozen nonzero categorical-input sensitivity are supported by
archived real-checkpoint experiments.

The fixed probe remains untrained and its categorical IDs are
not independently semantically validated. No improvement in
causal reasoning-action faithfulness, generalization, or full
benchmark task success is claimed.

The methodology manifest records the 17 supporting source-file
fingerprints at the Block 2 writing checkpoint. The earlier
Block 1 evidence-map fingerprint remains a historical snapshot.
"""

write_new_or_identical(NOTE, note)

append_once(DAILY, DAILY_HEADING, daily_section)

append_once(LEDGER, LEDGER_HEADING, ledger_section)

# The manifest does not include the living ledger or daily report.
# Its original 17 source fingerprints must remain unchanged.
for relative_path, fingerprint in manifest["source_file_sha256"].items():
    require(
        sha256_file(ROOT / relative_path) == fingerprint,
        "Post-documentation source fingerprint mismatch: "
        + relative_path,
    )

print()
print("Source-file fingerprints preserved: 17/17")
print("Independent negative tests recorded: 10/10")
print("Historical source files modified by documentation: 0")
print("SEPTEMBER 30 BLOCK 2 DOCUMENTATION: PASS")
