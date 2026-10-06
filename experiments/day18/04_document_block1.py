from pathlib import Path
import json, hashlib, subprocess

ROOT = Path(__file__).resolve().parents[2]

AUDIT = "outputs/day18/02_libero_demo_source_audit.json"
VERIFY = "outputs/day18/03_libero_source_audit_verification.txt"
REPORT = "reports/datasets/day18_libero_demo_source_audit.md"
NOTE = "notes/day18_block1_source_audit_interpretation.md"
DAILY = "reports/daily/2026-10-03_catchup.md"
LEDGER = "notes/paper1/claim_evidence_ledger.md"

HEADING = "## Day 18 Block 1 — Verified LIBERO Demonstration Source Audit"

def read(p):
    return Path(p).read_text(encoding="utf-8")

def load(p):
    return json.loads(read(p))

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def req(x,m):
    if not x:
        raise RuntimeError(m)

def git(*a):
    return subprocess.check_output(["git",*a]).decode().strip()

print("="*72)
print("DAY 18 BLOCK 1 — DOCUMENTATION")
print("="*72)

req(git("rev-parse","--short","HEAD")=="c4f546d","bad HEAD")
req(git("rev-parse","--short","origin/main")=="c4f546d","bad origin")

a = load(AUDIT)
v = read(VERIFY)

req(a["scheduled_research_date"]=="2026-10-03","bad schedule")
req(a["starting_commit"]=="c4f546d","bad start")
req("Negative tests: 13/13 PASS" in v,"verification missing")
req("DAY 18 BLOCK 1 INDEPENDENT VERIFICATION: PASS" in v,"verification failed")

s = a["scientific_status"]
req(s["expert_demonstration_files_locally_verified"] is False,"bad demo claim")
req(s["expert_episode_structure_verified"] is False,"bad episode claim")
req(s["expert_action_semantics_verified"] is False,"bad action claim")
req(s["real_reasoning_annotations_accepted"]==0,"bad annotation claim")
req(s["real_episode_safe_splits_verified"] is False,"bad split claim")

req(a["local_source_evidence"]["hdf5_text_found"] is False,"bad HDF5 claim")
req(a["local_dataset_state"]["file_count"]==0,"dataset state changed")

req(len(a["training_readiness_gates"])==7,"bad gates")
req(all(x=="unverified" for x in a["training_readiness_gates"].values()),"gate promoted")
req(all(x==0 for x in a["activity_counts"].values()),"unexpected activity")

note = """# Day 18 Block 1 — LIBERO Demonstration Source Audit

**Scheduled research date:** October 3, 2026.

**Catch-up execution:** October 6–7, 2026.

**Starting checkpoint:** `c4f546d`.

## Verified evidence

The local LIBERO checkout is pinned to:

`8f1084e3132a39270c3a13ebe37270a43ece2a01`

Origin:

`https://github.com/Lifelong-Robot-Learning/LIBERO.git`

The local source contains the official demonstration downloader:

`benchmark_scripts/download_libero_datasets.py`

The downloader contains all four inspected suite identifiers:

- `libero_spatial`
- `libero_object`
- `libero_goal`
- `libero_100`

Local source text also contains evidence for human teleoperation,
Hugging Face acquisition, and dataset licensing.

HDF5 format was NOT established by this source audit.

## Local data status

The configured LIBERO dataset directory contained zero files
during the audited preflight.

Therefore no genuine expert demonstration file, episode,
expert action structure, or real reasoning annotation was
verified during Block 1.

## Independent verification

13/13 deliberately corrupted cases were rejected.

## Research boundary

No download, package installation, inference, adapter training,
or simulator action occurred.

G1–G7 remain UNVERIFIED.

**Block 1 status:** Independently verified; Git checkpoint pending.
"""

Path(NOTE).write_text(note,encoding="utf-8")

daily = """# Day 18 Catch-up Research Record

**Scheduled research date:** October 3, 2026.

**Catch-up execution:** October 6–7, 2026.

**Starting checkpoint:** `c4f546d`.

## Block 1 — LIBERO Demonstration Source Provenance

Verified the local LIBERO source checkout and official
demonstration acquisition mechanism.

LIBERO commit:
`8f1084e3132a39270c3a13ebe37270a43ece2a01`

Verified four suite identifiers in the local downloader:
`libero_spatial`, `libero_object`, `libero_goal`, and `libero_100`.

Human-teleoperation, Hugging Face and dataset-license text
evidence were found in the pinned local source.

HDF5 format was not established by this audit.

The configured local demonstration directory contained zero files.

No expert trajectory files, real reasoning annotations,
episode-safe real splits, task success, or learned
faithfulness improvements were established.

Independent verification rejected 13/13 corruptions.

No downloads, installs, inference, training, or simulation occurred.

All seven training-readiness gates remain unverified.

**Block 1 status:** Independently verified; Git checkpoint pending.

## Remaining Day 18 Blocks

Block 2: demonstration acquisition and structural inventory.

Block 3: real episode/action/observation contract.

Block 4: readiness assessment and Day 18 closure.
"""

Path(DAILY).write_text(daily,encoding="utf-8")

ledger = read(LEDGER)

entry = f"""{HEADING}

**Scheduled research date:** October 3, 2026.

**Catch-up execution:** October 6–7, 2026.

**Evidence:** Local LIBERO checkout pinned at
`8f1084e3132a39270c3a13ebe37270a43ece2a01`;
official downloader identified; four suite identifiers verified;
13/13 independent negative tests rejected.

**Important limitation:** HDF5 format was not established.
No local expert demonstration files were verified.

**Readiness:** G1–G7 remain unverified.

**Experimental activity:** Zero downloads, installs, inference,
training, or simulator actions.
"""

req(ledger.count(HEADING)==0,"ledger entry already exists")

Path(LEDGER).write_text(
    ledger.rstrip()+"\n\n"+entry.strip()+"\n",
    encoding="utf-8"
)

form="reports/midterm/Midterm_Report_Draft.docx"
req(subprocess.run(["git","check-ignore","-q","--",form]).returncode==0,
    "university form protection changed")

print("PASS: interpretation note created")
print("PASS: Day 18 daily record created")
print("PASS: claim-evidence ledger updated")
print("PASS: HDF5 remains unverified")
print("PASS: expert demonstrations remain unverified")
print("PASS: G1-G7 remain unverified")
print("DAY 18 BLOCK 1 DOCUMENTATION: PASS")
