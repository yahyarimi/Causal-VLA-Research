from pathlib import Path
import json
import re
import subprocess

READINESS = Path("outputs/day18/13_readiness_assessment.json")
VERIFY = Path("outputs/day18/14_readiness_verification.txt")

NOTE = Path("notes/day18_block4_readiness_assessment.md")
CLOSURE_NOTE = Path("notes/day18_closure.md")

DAILY = Path("reports/daily/2026-10-03_catchup.md")
LEDGER = Path("notes/paper1/claim_evidence_ledger.md")

OUT_JSON = Path("outputs/day18/15_day18_closure.json")
OUT_TXT = Path("outputs/day18/15_day18_closure.txt")

EXPECTED_HEAD = "2832d7a"

def req(x, msg):
    if not x:
        raise RuntimeError(msg)

def git(*args):
    return subprocess.check_output(
        ["git", *args]
    ).decode().strip()

print("=" * 72)
print("DAY 18 BLOCK 4 — DOCUMENTATION AND DAY 18 CLOSURE")
print("=" * 72)

req(
    git("rev-parse", "--short", "HEAD") == EXPECTED_HEAD,
    "unexpected HEAD"
)
req(
    git("rev-parse", "--short", "origin/main") == EXPECTED_HEAD,
    "unexpected origin/main"
)

r = json.loads(READINESS.read_text())
v = VERIFY.read_text()

req(
    "PASS: 12/12 negative integrity tests rejected" in v,
    "negative verification missing"
)
req(
    "DAY 18 BLOCK 4 INDEPENDENT VERIFICATION: PASS" in v,
    "independent verification missing"
)

req(
    all(
        x["status"] == "unverified"
        for x in r["readiness_gates"].values()
    ),
    "gate falsely promoted"
)

req(
    r["day18_decision"]["training_ready"] is False,
    "training readiness falsely promoted"
)

# ---------------------------------------------------------------
# Readiness note
# ---------------------------------------------------------------

gate_lines = []

for name, info in r["readiness_gates"].items():
    gate_lines.append(
        f"- **{name}: UNVERIFIED.** "
        f"{info['blocking_requirement']}."
    )

NOTE.write_text(
f"""# Day 18 Block 4 — Readiness Assessment

**Scheduled research date:** October 3, 2026.

**Actual catch-up execution:** October 7, 2026.

**Starting checkpoint:** `2832d7a`.

## Verified Day 18 progress

Day 18 established a real LIBERO-Spatial data foundation:

- 10 pinned HDF5 task files;
- 6,237,050,764 local dataset bytes;
- 500 real demonstration episodes;
- 62,250 recorded timesteps;
- 61,750 valid within-episode one-step transitions;
- 500/500 terminal rewards equal to 1;
- 500/500 terminal dones equal to 1;
- consistent 7-D action vectors;
- OSC_POSE controller metadata;
- final action channel values exactly `-1` and `+1`;
- exact reasoning contract `(q,e,rho,u,g)`;
- gripper intention remains inside `u`;
- future observation is prohibited as current-time policy input.

The final action channel is consistent with gripper control, but
its `-1/+1` open/close sign convention remains unresolved.

## Readiness gates

{chr(10).join(gate_lines)}

## Decision

The real-data pipeline made substantial progress, but the project
is **not yet ready for native learned-adapter training**.

Accepted real five-field reasoning annotations remain **0**.

No real episode-safe train/validation/test split has yet been
created or independently verified.

No model inference, adapter training, or simulator rollout occurred
during Day 18.

All G1–G7 therefore remain **UNVERIFIED**.
"""
)

# ---------------------------------------------------------------
# Overall Day 18 closure note
# ---------------------------------------------------------------

CLOSURE_NOTE.write_text(
"""# Day 18 Closure

**Scheduled research date:** October 3, 2026.

**Catch-up execution:** October 6–7, 2026.

Day 18 is closed as a real-data provenance, acquisition,
structure, and transition-contract milestone.

## Block 1

Verified the LIBERO demonstration-source path and pinned the local
LIBERO source revision.

Checkpoint: `4589164`.

## Block 2

Downloaded and independently verified the real LIBERO-Spatial
demonstration files.

Verified:

- 10 HDF5 task files;
- 500 demonstration episodes;
- 62,250 timesteps;
- 50 demonstrations per task;
- episode lengths of 75–197;
- 500/500 terminal reward=1;
- 500/500 terminal done=1;
- 7-D actions;
- OSC_POSE metadata.

Checkpoint: `d6c7e5f`.

## Block 3

Constructed and independently verified the real transition unit:

`observation_t -> action_t -> observation_(t+1)`

for 61,750 within-episode transitions.

The reasoning representation remains exactly:

`(q,e,rho,u,g)`

with gripper intention inside `u`.

Future observation may support offline supervision or evaluation
of `g`, but cannot be exposed as current-time policy input.

Checkpoint: `2832d7a`.

## Block 4

Performed the final readiness assessment and an independent
integrity verification.

Twelve of twelve attempted integrity violations were correctly
rejected.

No readiness gate was promoted.

## Day 18 scientific conclusion

Day 18 establishes that real LIBERO trajectory data are locally
available, structurally valid, provenance-pinned, and usable for
episode-safe transition construction.

It does **not** establish real five-field reasoning ground truth,
a real leakage-safe dataset split, native adapter-loss integration,
parameter-isolated training, real evaluation controls, or
compute/safety readiness.

Therefore:

**G1–G7 remain UNVERIFIED.**

No model inference, adapter training, or simulator rollout was
performed during Day 18.
"""
)

# ---------------------------------------------------------------
# Update daily report
# ---------------------------------------------------------------

daily = DAILY.read_text()

daily = daily.replace(
    "**Block 2 status:** Independently verified; Git checkpoint pending.",
    "**Block 2 status:** Independently verified and committed as `d6c7e5f`."
)

daily = daily.replace(
    "**Block 3 status:** Independently verified; Git checkpoint pending.",
    "**Block 3 status:** Independently verified and committed as `2832d7a`."
)

# Remove obsolete remaining-block section if still present.
daily = re.sub(
    r"\n## Remaining Day 18 Blocks\n.*?(?=\n## |\Z)",
    "\n",
    daily,
    flags=re.S,
)

heading = "## Block 4 — Readiness Assessment and Day 18 Closure"

req(heading not in daily, "Block 4 already documented")

block = """## Block 4 — Readiness Assessment and Day 18 Closure

Performed an independent end-of-day readiness assessment over the
verified real-data evidence from Blocks 1–3.

Day 18 closes with:

- 10 real LIBERO-Spatial HDF5 task files;
- 500 demonstration episodes;
- 62,250 timesteps;
- 61,750 valid within-episode transitions;
- exact `(q,e,rho,u,g)` reasoning contract;
- gripper intention retained inside `u`;
- no future-state leakage into current policy input;
- zero accepted real reasoning annotations;
- no verified real episode-safe split;
- zero model inference, adapter training, or simulator rollout.

The final action component remains consistent with gripper control,
while its `-1/+1` open/close sign convention remains unresolved.

Independent Block 4 verification rejected 12/12 integrity-violation
cases.

**G1–G7 remain UNVERIFIED.**

**Training readiness: FALSE.**

**Day 18 status: CLOSED.**
"""

DAILY.write_text(
    daily.rstrip() + "\n\n" + block.strip() + "\n"
)

# ---------------------------------------------------------------
# Claim-evidence ledger
# ---------------------------------------------------------------

ledger = LEDGER.read_text()

ledger_heading = "## Day 18 Block 4 — Readiness Assessment and Closure"

req(
    ledger_heading not in ledger,
    "Block 4 ledger entry already exists"
)

entry = """## Day 18 Block 4 — Readiness Assessment and Closure

**Scheduled research date:** October 3, 2026.

**Actual catch-up execution:** October 7, 2026.

**Verified cumulative Day 18 evidence:** 10 LIBERO-Spatial HDF5
files, 500 real demonstration episodes, 62,250 timesteps and
61,750 valid within-episode transitions.

**Reasoning contract:** exactly `(q,e,rho,u,g)`.

**Accepted real reasoning annotations:** 0.

**Verified real episode-safe split:** no.

**Gripper semantics:** final action channel is consistent with
gripper control; the `-1/+1` open/close sign mapping remains
unverified.

**Independent Block 4 integrity verification:** 12/12 attempted
invalid promotions or contract violations were rejected.

**Readiness result:** G1–G7 remain UNVERIFIED.

**Training readiness:** FALSE.

**Model activity:** zero inference, adapter training and simulator
rollout.

**Day 18:** CLOSED without promoting unsupported claims.
"""

LEDGER.write_text(
    ledger.rstrip() + "\n\n" + entry.strip() + "\n"
)

# ---------------------------------------------------------------
# Machine-readable closure
# ---------------------------------------------------------------

closure = {
    "schema_version": "day18_closure_v1",
    "scheduled_research_date": "2026-10-03",
    "actual_final_closure_date": "2026-10-07",
    "starting_checkpoint_for_block4": EXPECTED_HEAD,

    "checkpoints": {
        "block1": "4589164",
        "block2": "d6c7e5f",
        "block3": "2832d7a",
    },

    "verified_real_data": {
        "task_files": 10,
        "episodes": 500,
        "timesteps": 62250,
        "within_episode_transitions": 61750,
    },

    "reasoning_fields": ["q", "e", "rho", "u", "g"],
    "gripper_intention_inside_u": True,
    "sixth_gripper_field": False,

    "accepted_real_reasoning_annotations": 0,
    "real_episode_safe_split_verified": False,

    "readiness_gates": {
        k: v["status"]
        for k, v in r["readiness_gates"].items()
    },

    "training_ready": False,

    "independent_block4_negative_tests": {
        "passed": 12,
        "total": 12,
    },

    "activity": {
        "model_inferences": 0,
        "adapter_training_steps": 0,
        "simulator_actions": 0,
    },

    "day18_status": "closed",
}

OUT_JSON.write_text(
    json.dumps(
        closure,
        indent=2,
        sort_keys=True
    ) + "\n"
)

OUT_TXT.write_text(
"""DAY 18 CLOSURE

Scheduled research date: 2026-10-03
Actual final closure date: 2026-10-07

Verified:
- 10 real LIBERO-Spatial HDF5 task files
- 500 demonstration episodes
- 62,250 timesteps
- 61,750 within-episode transitions
- exact (q,e,rho,u,g) contract
- 12/12 Block 4 negative integrity tests rejected

Not verified:
- real five-field reasoning ground truth
- real leakage-safe split
- native adapter-loss path
- parameter-isolated training
- real evaluation controls
- compute/safety readiness
- gripper -1/+1 open-close sign convention

G1-G7: UNVERIFIED
Training readiness: FALSE
Day 18: CLOSED
"""
)

print("PASS: Block 4 readiness note created")
print("PASS: Day 18 closure note created")
print("PASS: daily report closed")
print("PASS: claim-evidence ledger closed")
print("PASS: machine-readable closure created")
print("PASS: G1-G7 remain unverified")
print("PASS: training readiness remains FALSE")
print("DAY 18 BLOCK 4 DOCUMENTATION: PASS")
