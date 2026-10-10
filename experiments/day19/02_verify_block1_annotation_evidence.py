from pathlib import Path
import json
import subprocess
import h5py

DATA = Path.home() / "msc_thesis/data/libero/datasets/libero_spatial"
AUDIT = Path("outputs/day19/01_annotation_evidence_audit.json")

EXPECTED_HEAD = "6e967bd"
FIELDS = ["q", "e", "rho", "u", "g"]

def req(x, msg):
    if not x:
        raise RuntimeError(msg)

def git(*args):
    return subprocess.check_output(
        ["git", *args]
    ).decode().strip()

print("=" * 72)
print("DAY 19 BLOCK 1 — INDEPENDENT EVIDENCE VERIFICATION")
print("=" * 72)

req(
    git("rev-parse", "--short", "HEAD") == EXPECTED_HEAD,
    "unexpected HEAD"
)
req(
    git("rev-parse", "--short", "origin/main") == EXPECTED_HEAD,
    "unexpected origin/main"
)

a = json.loads(AUDIT.read_text())

# Independent real-data recount
files = sorted(DATA.glob("*.hdf5"))
req(len(files) == 10, "expected 10 HDF5 files")

episodes = 0

for path in files:
    with h5py.File(path, "r") as f:
        req("data" in f, "missing data group")
        episodes += len(f["data"].keys())

req(episodes == 500, "episode recount mismatch")

# Five-field integrity
req(a["reasoning_fields"] == FIELDS, "reasoning schema changed")

req(
    a["field_preflight"]["u"]
    ["gripper_intention_inside_u"] is True,
    "gripper intention missing from u"
)

req(
    a["annotation_status"]
    ["accepted_real_reasoning_annotations"] == 0,
    "accepted labels falsely promoted"
)

req(
    a["annotation_status"]
    ["candidate_real_reasoning_annotations"] == 0,
    "candidate labels unexpectedly created"
)

req(
    a["annotation_status"]
    ["human_reviewed_real_annotations"] == 0,
    "human-reviewed labels unexpectedly created"
)

# Evidence boundaries
ev = a["evidence_classes"]

req(
    "task-level text does not itself provide "
    "timestep-level reasoning labels"
    in ev["task_level_context"]["restriction"],
    "task/timestep boundary missing"
)

req(
    ev["future_observation_t_plus_1"]["status"]
    == "offline annotation/evaluation evidence only",
    "future evidence status changed"
)

req(
    "must not be exposed as current policy input"
    in ev["future_observation_t_plus_1"]["restriction"],
    "future-state leakage protection missing"
)

req(
    "sign semantics remain unverified"
    in ev["expert_action_t"]["restriction"],
    "gripper sign uncertainty missing"
)

# Readiness
req(
    len(a["gate_status"]) == 7,
    "expected G1-G7"
)

req(
    all(
        v == "unverified"
        for v in a["gate_status"].values()
    ),
    "gate falsely promoted"
)

req(a["training_ready"] is False, "training falsely ready")

activity = a["activity"]

req(activity["model_inferences"] == 0, "unexpected inference")
req(activity["training_steps"] == 0, "unexpected training")
req(activity["simulator_actions"] == 0, "unexpected simulation")

# Prohibited-rule coverage
prohibited = "\n".join(a["prohibited_shortcuts"]).lower()

for required in [
    "task filename",
    "language instruction",
    "sixth gripper",
    "observation_(t+1)",
    "bddl",
    "initialization",
    "accepted ground truth",
]:
    req(required in prohibited, f"missing prohibition: {required}")

print("PASS: independently verified 10 task files / 500 episodes")
print("PASS: exact five-field schema (q,e,rho,u,g)")
print("PASS: gripper intention remains inside u")
print("PASS: task-level text is not timestep-level reasoning")
print("PASS: future-state leakage boundary preserved")
print("PASS: gripper sign semantics remain unresolved")
print("PASS: zero candidate/accepted/reviewed real annotations")
print("PASS: G1-G7 remain unverified")
print("PASS: training readiness remains FALSE")
print("PASS: zero inference/training/simulation")
print("DAY 19 BLOCK 1 INDEPENDENT VERIFICATION: PASS")
