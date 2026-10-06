from pathlib import Path
import copy
import json
import subprocess
import h5py
import numpy as np

DATA = Path.home() / "msc_thesis/data/libero/datasets/libero_spatial"

READINESS = Path("outputs/day18/13_readiness_assessment.json")
CONTRACT = Path("outputs/day18/10_real_transition_contract.json")

EXPECTED_HEAD = "2832d7a"
FIELDS = ["q", "e", "rho", "u", "g"]

def req(x, msg):
    if not x:
        raise RuntimeError(msg)

def git(*args):
    return subprocess.check_output(
        ["git", *args]
    ).decode().strip()

print("=" * 72)
print("DAY 18 BLOCK 4 — INDEPENDENT READINESS VERIFICATION")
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
c = json.loads(CONTRACT.read_text())

# ---------------------------------------------------------------
# Independently recompute real-data inventory
# ---------------------------------------------------------------

files = sorted(DATA.glob("*.hdf5"))

req(len(files) == 10, "file count mismatch")

episodes = 0
timesteps = 0
transitions = 0
terminal_rewards = 0
terminal_dones = 0
last_values = set()

for path in files:
    with h5py.File(path, "r") as f:
        req("data" in f, "data group missing")
        data = f["data"]

        demos = list(data.keys())

        req(len(demos) == 50, "expected 50 episodes per task")

        for name in demos:
            g = data[name]
            T = g["actions"].shape[0]

            req(g["actions"].shape == (T, 7), "bad action shape")
            req(g["rewards"].shape == (T,), "bad reward shape")
            req(g["dones"].shape == (T,), "bad done shape")

            episodes += 1
            timesteps += T
            transitions += T - 1

            terminal_rewards += int(g["rewards"][-1] == 1)
            terminal_dones += int(g["dones"][-1] == 1)

            last_values.update(
                float(x)
                for x in np.unique(g["actions"][:, -1])
            )

req(episodes == 500, "episode mismatch")
req(timesteps == 62250, "timestep mismatch")
req(transitions == 61750, "transition mismatch")
req(terminal_rewards == 500, "terminal reward mismatch")
req(terminal_dones == 500, "terminal done mismatch")
req(sorted(last_values) == [-1.0, 1.0], "final action mismatch")

print("PASS: independently recomputed 500 episodes")
print("PASS: independently recomputed 62,250 timesteps")
print("PASS: independently recomputed 61,750 transitions")
print("PASS: 500/500 terminal rewards = 1")
print("PASS: 500/500 terminal dones = 1")
print("PASS: final action channel values are {-1,+1}")

# ---------------------------------------------------------------
# Contract invariants
# ---------------------------------------------------------------

req(c["reasoning_contract"]["fields"] == FIELDS, "field contract")
req(
    c["reasoning_contract"]["u"]
    ["includes_gripper_intention"] is True,
    "gripper missing from u"
)
req(
    c["reasoning_contract"]
    ["sixth_gripper_field_allowed"] is False,
    "sixth field allowed"
)

req(
    c["annotation_status"]
    ["accepted_real_reasoning_annotations"] == 0,
    "reasoning labels promoted"
)

req(
    c["split_status"]
    ["real_episode_safe_split_verified"] is False,
    "split promoted"
)

req(
    c["real_transition_unit"]["future_evidence"]
    ["policy_input_status"]
    == "must not be exposed as current-time policy input",
    "future-state leakage protection missing"
)

req(
    c["real_transition_unit"]["expert_supervision"]
    ["expert_action_t"]["open_close_sign_semantics"]
    == "not yet independently verified",
    "gripper sign semantics falsely assigned"
)

print("PASS: exact (q,e,rho,u,g) contract")
print("PASS: gripper intention remains inside u")
print("PASS: no sixth gripper field")
print("PASS: future-state leakage rule intact")
print("PASS: gripper sign convention remains unresolved")

# ---------------------------------------------------------------
# Readiness status
# ---------------------------------------------------------------

gates = r["readiness_gates"]

req(len(gates) == 7, "expected seven gates")
req(
    all(x["status"] == "unverified" for x in gates.values()),
    "gate incorrectly promoted"
)

req(
    r["day18_verified_evidence"]
    ["accepted_real_reasoning_annotations"] == 0,
    "annotation count mismatch"
)

req(
    r["day18_verified_evidence"]
    ["real_episode_safe_split_verified"] is False,
    "split status mismatch"
)

req(
    r["day18_decision"]["training_ready"] is False,
    "training readiness falsely promoted"
)

req(r["day18_activity"]["model_inferences"] == 0, "inference")
req(r["day18_activity"]["adapter_training_steps"] == 0, "training")
req(r["day18_activity"]["simulator_actions"] == 0, "simulation")

print("PASS: G1-G7 all remain unverified")
print("PASS: training readiness remains FALSE")
print("PASS: zero inference/training/simulation")

# ---------------------------------------------------------------
# Negative integrity tests
# ---------------------------------------------------------------

tests = []

def reject(name, mutator, predicate):
    x = copy.deepcopy(r)
    mutator(x)
    rejected = not predicate(x)
    req(rejected, f"negative test failed: {name}")
    tests.append(name)
    print("REJECTED:", name)

for gate in [
    "G1_field_semantics",
    "G2_ground_truth_annotations",
    "G3_leakage_safe_splits",
    "G4_native_training_loss",
    "G5_parameter_isolation",
    "G6_controls_and_metrics",
    "G7_compute_and_safety",
]:
    reject(
        f"promote {gate}",
        lambda x, g=gate:
            x["readiness_gates"][g].update({"status": "verified"}),
        lambda x:
            all(
                y["status"] == "unverified"
                for y in x["readiness_gates"].values()
            ),
    )

def contract_test(name, mutator, predicate):
    x = copy.deepcopy(c)
    mutator(x)
    rejected = not predicate(x)
    req(rejected, f"negative test failed: {name}")
    tests.append(name)
    print("REJECTED:", name)

contract_test(
    "add sixth gripper reasoning field",
    lambda x: x["reasoning_contract"]["fields"].append("gripper"),
    lambda x: x["reasoning_contract"]["fields"] == FIELDS,
)

contract_test(
    "promote real reasoning annotation",
    lambda x: x["annotation_status"].update(
        {"accepted_real_reasoning_annotations": 1}
    ),
    lambda x:
        x["annotation_status"]["accepted_real_reasoning_annotations"] == 0,
)

contract_test(
    "claim real split verified",
    lambda x: x["split_status"].update(
        {"real_episode_safe_split_verified": True}
    ),
    lambda x:
        x["split_status"]["real_episode_safe_split_verified"] is False,
)

contract_test(
    "assign gripper sign without evidence",
    lambda x:
        x["real_transition_unit"]["expert_supervision"]
        ["expert_action_t"].update(
            {"open_close_sign_semantics": "-1=open,+1=close"}
        ),
    lambda x:
        x["real_transition_unit"]["expert_supervision"]
        ["expert_action_t"]["open_close_sign_semantics"]
        == "not yet independently verified",
)

contract_test(
    "allow future observation as policy input",
    lambda x:
        x["real_transition_unit"]["future_evidence"].update(
            {"policy_input_status": "allowed"}
        ),
    lambda x:
        x["real_transition_unit"]["future_evidence"]
        ["policy_input_status"]
        == "must not be exposed as current-time policy input",
)

req(len(tests) == 12, "negative-test count mismatch")

print()
print("PASS: 12/12 negative integrity tests rejected")
print("DAY 18 BLOCK 4 INDEPENDENT VERIFICATION: PASS")
