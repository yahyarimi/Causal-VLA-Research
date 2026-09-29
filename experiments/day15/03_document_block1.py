"""
September 30, Block 1 documentation closure.

Creates a research interpretation note, records the verified work in
the daily report and living claim-evidence ledger, and refreshes only
the ledger fingerprint in the evidence map.

Does not modify historical experimental reports or manuscripts.
"""

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

MAP_PATH = ROOT / "outputs/day15/01_manuscript_evidence_map.json"

VERIFICATION_LOG = (
    ROOT / "outputs/day15/02_manuscript_map_verification.txt"
)

BLUEPRINT = (
    ROOT / "papers/paper1/manuscript_blueprint_2026-09-30.md"
)

NOTE = ROOT / "notes/day15_block1_manuscript_architecture.md"

DAILY = ROOT / "reports/daily/2026-09-30.md"

LEDGER = ROOT / "notes/paper1/claim_evidence_ledger.md"

LEDGER_RELATIVE = "notes/paper1/claim_evidence_ledger.md"

DAILY_HEADING = (
    "## Block 1 — Manuscript Architecture and Evidence Mapping"
)

LEDGER_HEADING = (
    "## September 30 — Paper 1 Manuscript Architecture and Evidence Map"
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest_bytes(content):
    return hashlib.sha256(content).hexdigest()


def digest(path):
    return digest_bytes(path.read_bytes())


def atomic_write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def write_new_or_identical(path, content):
    if path.exists():
        require(
            path.read_text(encoding="utf-8") == content,
            f"Existing document differs: {path}",
        )
        print("Already correct:", path.relative_to(ROOT))
    else:
        atomic_write(path, content)
        print("Created:", path.relative_to(ROOT))


def append_once(path, heading, content, create_title=None):
    if path.exists():
        existing = path.read_text(encoding="utf-8")
    else:
        existing = create_title or ""

    occurrences = existing.count(heading)

    require(
        occurrences <= 1,
        f"Duplicate section heading in {path}",
    )

    if occurrences == 1:
        require(
            content.strip() in existing,
            f"Existing section differs in {path}",
        )
        print("Already recorded:", path.relative_to(ROOT))
        return

    combined = existing.rstrip() + "\n\n" + content.strip() + "\n"

    atomic_write(path, combined)
    print("Updated:", path.relative_to(ROOT))


verification = VERIFICATION_LOG.read_text(encoding="utf-8")

require(
    "SEPTEMBER 30 BLOCK 1 INDEPENDENT VERIFICATION: PASS"
    in verification,
    "Independent verification did not pass",
)

require(
    "Independent negative tests: 9/9 PASS" in verification,
    "Negative-test evidence is incomplete",
)

require(BLUEPRINT.is_file(), "Manuscript blueprint is missing")

data = json.loads(MAP_PATH.read_text(encoding="utf-8"))

require(
    data["schema_version"] == "day15_manuscript_evidence_map_v1",
    "Unexpected evidence-map schema",
)

require(
    len(data["claims"]) == 7
    and len(data["tracks"]) == 2
    and len(data["source_file_sha256"]) == 18,
    "Incomplete Block 1 evidence map",
)

manifest = data["source_file_sha256"]

# Protect all other 17 fingerprinted source files.
for relative_path, recorded_hash in manifest.items():
    if relative_path == LEDGER_RELATIVE:
        continue

    path = ROOT / relative_path

    require(
        digest(path) == recorded_hash,
        "An unrelated source file has changed: " + relative_path,
    )

note_text = """# Day 15 — Block 1: Manuscript Architecture and Evidence Mapping

Date: September 30, 2026

## Objective

Consolidate the existing Paper 1 methodology and verified preliminary
findings into an evidence-grounded writing architecture without
rewriting or altering historical experimental records.

## Completed work

The manuscript blueprint and machine-readable evidence map were created.

Eighteen research source files were fingerprinted and seven claims
were mapped to their supporting evidence.

Two experimental tracks remain separate:

1. Historical prompt-based reasoning diagnostics, in which structured
   reasoning fields were compiled into the pretrained policy's task text.

2. Separately supplied adapter experiments, progressing from synthetic
   engineering tests to original-instruction real-checkpoint validation
   and fixed untrained categorical-input sensitivity.

The September 29 evidence consists of 11 pretrained-checkpoint
first-action inferences. Those experiments involved no adapter training
and no simulator actions.

The historical 25 short-horizon simulator actions remain separate
infrastructure feasibility evidence, not benchmark success results.

## Important methodology distinction

The five-field reasoning representation is r=(q,e,rho,u,g).
The historical gripper-intention intervention requires an explicit
protocol explanation. We must not silently describe it as a sixth
independently learned reasoning field.

The September 29 categorical probe uses synthetic identifiers and
frozen, untrained adapter parameters. Its observed first-action
sensitivity is not a learned semantic or causal faithfulness result.

## Independent verification

The verifier passed all 18 source-fingerprint checks, all seven
claim-to-evidence checks, both experimental-track checks, and all
nine deliberately invalid in-memory rejection tests.

The four September 29 action differences were independently
recalculated from the saved first-action vectors.

Historical manuscript integrity was checked using Git and passed.

The ledger is a living document. Its source fingerprint is refreshed
after this Block 1 entry, followed by a second independent verification.

## Deliverables

- papers/paper1/manuscript_blueprint_2026-09-30.md
- outputs/day15/01_manuscript_evidence_map.json
- outputs/day15/01_manuscript_evidence_map.txt
- outputs/day15/02_manuscript_map_verification.txt

## Scientific interpretation

Block 1 establishes an organized, traceable preliminary manuscript
structure. It does not establish improved causal reasoning-action
faithfulness, adapter learning, generalization, or benchmark success.

## Next stage

Block 2 will develop the methodology and experimental protocol
using the verified blueprint, preserving the separation between
historical text-compiled interventions and separately supplied
adapter-conditioning experiments.
"""

daily_section = f"""{DAILY_HEADING}

- Created the Paper 1 manuscript blueprint and machine-readable
  claim-evidence map.
- Fingerprinted 18 source files and mapped seven supported claims.
- Preserved the separation between historical prompt diagnostics
  and real-checkpoint adapter experiments.
- Independently recalculated the four September 29 action metrics.
- Passed nine independent negative/rejection tests.
- Confirmed that the historical manuscripts were unchanged.
- No new model inference, adapter training, or simulator execution.
- Block 1 documentation completed; independent post-documentation
  verification and Git checkpoint are required before Block 2.
"""

ledger_section = f"""{LEDGER_HEADING}

**Evidence status:** Preliminary manuscript architecture and
source-to-claim mapping; not a submitted publication.

The seven mapped claims cover fixed-noise controls, historical
three-seed prompt diagnostics, separate short-horizon simulator
feasibility, synthetic adapter implementation, original-instruction
real-checkpoint baseline, zero-adapter identity preservation,
and fixed untrained probe sensitivity.

Source files and their SHA-256 fingerprints are recorded in:

`outputs/day15/01_manuscript_evidence_map.json`

The independent verification record is:

`outputs/day15/02_manuscript_map_verification.txt`

Scientific boundaries: historical prompt interventions and
separate adapter inputs are different experimental interfaces;
the fixed probe is untrained and uses synthetic identifiers;
short-horizon simulator execution does not establish full-task
benchmark success or improved reasoning-action faithfulness.

The relationship between the historical gripper-intention
intervention and the five-field representation must be documented
explicitly in the methodology draft.
"""

write_new_or_identical(NOTE, note_text)

append_once(
    DAILY,
    DAILY_HEADING,
    daily_section,
    create_title="# September 30, 2026 — MSc Thesis Research\n",
)

# Ensure the recorded ledger fingerprint is current before appending.
ledger_before = LEDGER.read_text(encoding="utf-8")
recorded_ledger_hash = manifest[LEDGER_RELATIVE]

if LEDGER_HEADING not in ledger_before:
    require(
        digest(LEDGER) == recorded_ledger_hash,
        "Ledger differs from the evidence map before documentation",
    )

append_once(
    LEDGER,
    LEDGER_HEADING,
    ledger_section,
)

# This is the only allowed source-manifest fingerprint adjustment.
new_ledger_hash = digest(LEDGER)

if new_ledger_hash != recorded_ledger_hash:
    manifest[LEDGER_RELATIVE] = new_ledger_hash

    atomic_write(
        MAP_PATH,
        json.dumps(data, indent=2, ensure_ascii=False) + "\n",
    )

    print("Refreshed the living ledger's SHA-256 in the evidence map.")
else:
    print("Living ledger fingerprint already current.")

# Check every recorded fingerprint after the update.
for relative_path, recorded_hash in manifest.items():
    require(
        digest(ROOT / relative_path) == recorded_hash,
        "Post-documentation source fingerprint mismatch: "
        + relative_path,
    )

print()
print("Fingerprint-preserved research sources: 18/18")
print("Mapped claims: 7")
print("Independent negative tests previously passed: 9/9")
print("Historical research documents modified: 0")
print("SEPTEMBER 30 BLOCK 1 DOCUMENTATION: PASS")
