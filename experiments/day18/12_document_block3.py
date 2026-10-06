from pathlib import Path
import json
import subprocess

HEAD = "d6c7e5f"

DAILY = Path("reports/daily/2026-10-03_catchup.md")
LEDGER = Path("notes/paper1/claim_evidence_ledger.md")
CONTRACT = Path("outputs/day18/10_real_transition_contract.json")
VERIFY = Path("outputs/day18/11_real_transition_contract_verification.txt")

def req(x, msg):
    if not x:
        raise RuntimeError(msg)

def git(*args):
    return subprocess.check_output(
        ["git", *args]
    ).decode().strip()

print("=" * 72)
print("DAY 18 BLOCK 3 — DOCUMENTATION")
print("=" * 72)

req(git("rev-parse", "--short", "HEAD") == HEAD, "unexpected HEAD")
req(git("rev-parse", "--short", "origin/main") == HEAD, "unexpected origin")

c = json.loads(CONTRACT.read_text())
v = VERIFY.read_text()

req(c["dataset"]["episode_count"] == 500, "episode count")
req(c["dataset"]["timestep_count"] == 62250, "timestep count")
req(
    c["dataset"]["within_episode_transition_count"] == 61750,
    "transition count"
)

req(
    c["reasoning_contract"]["fields"]
    == ["q", "e", "rho", "u", "g"],
    "five-field contract changed"
)

req(
    c["reasoning_contract"]["u"]["includes_gripper_intention"] is True,
    "gripper intention missing"
)

req(
    c["reasoning_contract"]["sixth_gripper_field_allowed"] is False,
    "sixth field incorrectly allowed"
)

req(
    c["annotation_status"]["accepted_real_reasoning_annotations"] == 0,
    "reasoning labels falsely accepted"
)

req(
    all(
        x == "unverified"
        for x in c["training_readiness_gates"].values()
    ),
    "gate falsely promoted"
)

req(
    "DAY 18 BLOCK 3 INDEPENDENT VERIFICATION: PASS" in v,
    "independent verification missing"
)

# ------------------------------------------------------------------
# Daily record
# ------------------------------------------------------------------

daily = DAILY.read_text()

heading = "## Block 3 — Real Episode/Action/Observation Transition Contract"

req(heading not in daily, "Block 3 already documented in daily report")

block = """## Block 3 — Real Episode/Action/Observation Transition Contract

Constructed and independently verified the real LIBERO-Spatial
transition contract.

Verified inventory:

- 10 task files;
- 500 real demonstration episodes;
- 62,250 recorded timesteps;
- 61,750 valid within-episode one-step transitions.

The valid transition unit is:

`observation_t -> expert_action_t -> observation_(t+1)`

with `0 <= t < T-1`, so no transition crosses an episode boundary.

The reasoning representation remains exactly:

`(q, e, rho, u, g)`

where `u` includes gripper intention. No sixth gripper field is
permitted.

Future observation `observation_(t+1)` may be used only for
offline supervision, review, or evaluation of expected state `g`.
It must not be exposed as current-time policy input.

The expert action remains 7-D. Indices 0–5 correspond to the
OSC pose-control portion and index 6 is the preserved final
control channel consistent with gripper control.

The `-1/+1` gripper open/close sign convention remains unverified.

Accepted real five-field reasoning annotations remain **0**.

No real episode-safe train/validation/test split has yet been
created or verified.

An independent verifier recomputed all episode, timestep and
transition counts and rejected 10/10 integrity-violation cases.

G1–G7 remain unverified.

No model inference, adapter training, or simulator rollout occurred.

**Block 3 status:** Independently verified; Git checkpoint pending.
"""

DAILY.write_text(
    daily.rstrip() + "\n\n" + block.strip() + "\n"
)

# ------------------------------------------------------------------
# Claim-evidence ledger
# ------------------------------------------------------------------

ledger = LEDGER.read_text()

ledger_heading = (
    "## Day 18 Block 3 — Verified Real Transition Contract"
)

req(
    ledger_heading not in ledger,
    "Block 3 already documented in ledger"
)

entry = """## Day 18 Block 3 — Verified Real Transition Contract

**Scheduled research date:** October 3, 2026.

**Actual catch-up execution:** October 7, 2026.

**Starting checkpoint:** `d6c7e5f`.

**Verified evidence:** 500 real LIBERO-Spatial demonstration
episodes, 62,250 timesteps and 61,750 valid within-episode
one-step transitions.

**Transition unit:**

`observation_t -> expert_action_t -> observation_(t+1)`

with no cross-episode transitions.

**Reasoning representation:** exactly `(q,e,rho,u,g)`.

`u` includes gripper intention; no sixth gripper field is allowed.

**Future-state constraint:** `observation_(t+1)` may supervise or
evaluate `g` offline but must not be exposed as current-time
policy input.

**Action contract:** 7-D actions; indices 0–5 are associated with
OSC pose control and index 6 is the preserved final control
channel consistent with gripper control.

The `-1/+1` open/close sign convention remains unresolved.

**Accepted real reasoning annotations:** 0.

**Real episode-safe split:** not yet created or verified.

**Independent integrity verification:** 10/10 negative tests
correctly rejected.

**Readiness:** G1–G7 remain unverified.

**Model activity:** zero inference, adapter training and simulator
rollout.
"""

LEDGER.write_text(
    ledger.rstrip() + "\n\n" + entry.strip() + "\n"
)

print("PASS: daily report updated")
print("PASS: claim-evidence ledger updated")
print("PASS: 61,750-transition evidence preserved")
print("PASS: exact (q,e,rho,u,g) contract preserved")
print("PASS: gripper intention remains inside u")
print("PASS: zero accepted real reasoning annotations")
print("PASS: G1-G7 remain unverified")
print("DAY 18 BLOCK 3 DOCUMENTATION: PASS")
