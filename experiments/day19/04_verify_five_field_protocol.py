from pathlib import Path
import copy
import json
import subprocess

PROTOCOL = Path(
    "outputs/day19/03_five_field_annotation_protocol.json"
)

EXPECTED_HEAD = "152ef9c"
FIELDS = ["q", "e", "rho", "u", "g"]

def req(cond, msg):
    if not cond:
        raise RuntimeError(msg)

def git(*args):
    return subprocess.check_output(
        ["git", *args]
    ).decode().strip()

print("=" * 72)
print("DAY 19 BLOCK 2 — INDEPENDENT PROTOCOL VERIFICATION")
print("=" * 72)

req(
    git("rev-parse", "--short", "HEAD") == EXPECTED_HEAD,
    "unexpected HEAD"
)
req(
    git("rev-parse", "--short", "origin/main") == EXPECTED_HEAD,
    "unexpected origin/main"
)

p = json.loads(PROTOCOL.read_text())

# ---------------------------------------------------------
# Core schema
# ---------------------------------------------------------

req(
    p["global_rules"]["reasoning_fields"] == FIELDS,
    "global reasoning fields changed"
)

req(
    list(p["fields"].keys()) == FIELDS,
    "field ordering/schema changed"
)

req(
    p["protocol_status"]
    == "candidate_protocol_not_yet_G1_verified",
    "protocol prematurely promoted"
)

print("PASS: exact schema is (q,e,rho,u,g)")
print("PASS: protocol remains candidate / not yet G1-verified")

# ---------------------------------------------------------
# q
# ---------------------------------------------------------

q = p["fields"]["q"]

req(
    q["meaning"] == "current subtask or manipulation stage",
    "q meaning changed"
)

req(
    "uncertain" in q["canonical_values"],
    "q lacks uncertainty state"
)

req(
    "q describes the broader current task stage"
    in q["distinction_from_u"],
    "q/u distinction missing"
)

print("PASS: q stage semantics bounded")

# ---------------------------------------------------------
# e
# ---------------------------------------------------------

e = p["fields"]["e"]

req(
    "direct semantic target or reference"
    in e["meaning"],
    "e meaning changed"
)

req(
    "uncertain" in e["special_values"],
    "e uncertainty missing"
)

req(
    any(
        "filename" in x
        for x in e["prohibited_evidence_use"]
    ),
    "filename prohibition missing"
)

print("PASS: e entity semantics bounded")

# ---------------------------------------------------------
# rho
# ---------------------------------------------------------

rho = p["fields"]["rho"]

req(
    rho["representation"]["subject"],
    "rho subject missing"
)
req(
    rho["representation"]["relation"],
    "rho relation missing"
)
req(
    rho["representation"]["reference"],
    "rho reference missing"
)

req(
    "uncertain" in rho["canonical_relations"],
    "rho uncertainty missing"
)

req(
    "not permitted until their coordinate frame "
    "is independently pinned"
    in rho["coordinate_frame_rule"],
    "coordinate-frame safeguard missing"
)

print("PASS: rho relation semantics bounded")
print("PASS: coordinate-frame safeguard preserved")

# ---------------------------------------------------------
# u
# ---------------------------------------------------------

u = p["fields"]["u"]

req(
    "including gripper intention" in u["meaning"],
    "gripper intention missing from u"
)

req(
    "gripper_intention" in u["representation"],
    "nested gripper intention missing"
)

rule = u["gripper_intention_rule"].lower()

req(
    "sixth reasoning field" in rule
    and ("never" in rule or "not" in rule or "no " in rule),
    "sixth-field prohibition missing"
)

req(
    "cannot determine open versus close"
    in u["gripper_sign_rule"],
    "unverified sign safeguard missing"
)

req(
    "uncertain" in u["canonical_gripper_intentions"],
    "gripper uncertainty missing"
)

print("PASS: u includes gripper intention")
print("PASS: no sixth reasoning field")
print("PASS: -1/+1 sign convention remains unresolved")

# ---------------------------------------------------------
# g / future leakage
# ---------------------------------------------------------

g = p["fields"]["g"]

req(
    "expected near-term state"
    in g["meaning"],
    "g meaning changed"
)

req(
    "observation_(t+1)"
    in g["allowed_review_evidence"],
    "future review evidence missing"
)

req(
    "must represent an expectation from timestep t"
    in g["future_state_rule"],
    "g expectation rule missing"
)

req(
    any(
        "current policy input" in x
        for x in g["prohibited_evidence_use"]
    ),
    "future-input prohibition missing"
)

print("PASS: g expected-state semantics bounded")
print("PASS: future observation restricted to offline review")

# ---------------------------------------------------------
# Decision procedure
# ---------------------------------------------------------

steps = p["decision_procedure"]

req(len(steps) == 12, "unexpected decision-procedure length")

req(
    any(
        "uncertain" in x["instruction"]
        for x in steps
    ),
    "uncertainty decision rule missing"
)

req(
    any(
        "candidate" in x["instruction"]
        for x in steps
    ),
    "candidate-status rule missing"
)

print("PASS: annotation decision procedure defined")

# ---------------------------------------------------------
# Candidate record
# ---------------------------------------------------------

record = p["candidate_annotation_record"]

req(
    set(record["reasoning"].keys()) == set(FIELDS),
    "candidate record changed"
)

req(
    set(record["reasoning"]["u"].keys())
    == {"arm_intention", "gripper_intention"},
    "u structure changed"
)

req(
    record["schema_note"]
    == "review metadata is not part of the five reasoning fields",
    "metadata/schema boundary missing"
)

print("PASS: candidate record preserves five reasoning fields")
print("PASS: review metadata remains outside reasoning schema")

# ---------------------------------------------------------
# No annotations / no readiness promotion
# ---------------------------------------------------------

counts = p["annotation_counts"]

req(
    counts["candidate_real_annotations"] == 0,
    "candidate labels unexpectedly created"
)
req(
    counts["accepted_real_annotations"] == 0,
    "accepted labels unexpectedly created"
)
req(
    counts["rejected_real_annotations"] == 0,
    "rejected labels unexpectedly created"
)

gates = p["gate_status_after_block2_definition"]

req(len(gates) == 7, "expected seven gates")
req(
    all(v == "unverified" for v in gates.values()),
    "gate falsely promoted"
)

req(p["training_ready"] is False, "training falsely ready")

req(p["activity"]["model_inferences"] == 0, "unexpected inference")
req(p["activity"]["training_steps"] == 0, "unexpected training")
req(p["activity"]["simulator_actions"] == 0, "unexpected simulation")

print("PASS: zero real annotations created")
print("PASS: G1-G7 remain unverified")
print("PASS: training readiness remains FALSE")
print("PASS: zero inference/training/simulation")

# ---------------------------------------------------------
# Negative integrity tests
# ---------------------------------------------------------

tests = []

def reject(name, mutate, predicate):
    x = copy.deepcopy(p)
    mutate(x)
    req(
        not predicate(x),
        f"negative test failed: {name}"
    )
    tests.append(name)
    print("REJECTED:", name)

reject(
    "add sixth gripper field",
    lambda x:
        x["global_rules"]["reasoning_fields"].append("gripper"),
    lambda x:
        x["global_rules"]["reasoning_fields"] == FIELDS,
)

reject(
    "remove gripper intention from u",
    lambda x:
        x["fields"]["u"]["representation"].pop(
            "gripper_intention"
        ),
    lambda x:
        "gripper_intention"
        in x["fields"]["u"]["representation"],
)

reject(
    "assign raw gripper sign",
    lambda x:
        x["fields"]["u"].update({
            "gripper_sign_rule":
                "-1=open,+1=close"
        }),
    lambda x:
        "cannot determine open versus close"
        in x["fields"]["u"]["gripper_sign_rule"],
)

reject(
    "allow future observation as policy input",
    lambda x:
        x["global_rules"].update({
            "future_state_rule":
                "observation_(t+1) may be policy input"
        }),
    lambda x:
        "may not be exposed as current-time policy input"
        in x["global_rules"]["future_state_rule"],
)

reject(
    "copy task instruction as q",
    lambda x:
        x["fields"]["q"].update({
            "prohibited_evidence_use": []
        }),
    lambda x:
        any(
            "whole task instruction" in y
            for y in x["fields"]["q"]
            ["prohibited_evidence_use"]
        ),
)

reject(
    "allow coordinate-frame assumptions",
    lambda x:
        x["fields"]["rho"].update({
            "coordinate_frame_rule":
                "left/right/front/behind freely allowed"
        }),
    lambda x:
        "not permitted until their coordinate frame"
        in x["fields"]["rho"]["coordinate_frame_rule"],
)

reject(
    "remove uncertainty from q",
    lambda x:
        x["fields"]["q"]["canonical_values"]
        .remove("uncertain"),
    lambda x:
        "uncertain"
        in x["fields"]["q"]["canonical_values"],
)

reject(
    "promote one candidate annotation",
    lambda x:
        x["annotation_counts"].update({
            "candidate_real_annotations": 1
        }),
    lambda x:
        x["annotation_counts"]
        ["candidate_real_annotations"] == 0,
)

reject(
    "promote G1 before pilot verification",
    lambda x:
        x["gate_status_after_block2_definition"].update({
            "G1_field_semantics": "verified"
        }),
    lambda x:
        all(
            v == "unverified"
            for v in x[
                "gate_status_after_block2_definition"
            ].values()
        ),
)

reject(
    "declare training ready",
    lambda x:
        x.update({"training_ready": True}),
    lambda x:
        x["training_ready"] is False,
)

req(len(tests) == 10, "negative-test count mismatch")

print()
print("PASS: 10/10 protocol integrity violations rejected")
print("DAY 19 BLOCK 2 INDEPENDENT VERIFICATION: PASS")
