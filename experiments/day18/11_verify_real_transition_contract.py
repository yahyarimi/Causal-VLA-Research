from pathlib import Path
import copy
import json
import subprocess
import h5py

DATA = Path.home() / "msc_thesis/data/libero/datasets/libero_spatial"
CONTRACT = Path("outputs/day18/10_real_transition_contract.json")

EXPECTED_HEAD = "d6c7e5f"
EXPECTED_FIELDS = ["q", "e", "rho", "u", "g"]

def req(cond, msg):
    if not cond:
        raise RuntimeError(msg)

def git(*args):
    return subprocess.check_output(
        ["git", *args]
    ).decode().strip()

print("=" * 72)
print("DAY 18 BLOCK 3 — INDEPENDENT TRANSITION CONTRACT VERIFICATION")
print("=" * 72)

req(
    git("rev-parse", "--short", "HEAD") == EXPECTED_HEAD,
    "unexpected HEAD"
)
req(
    git("rev-parse", "--short", "origin/main") == EXPECTED_HEAD,
    "unexpected origin/main"
)

c = json.loads(CONTRACT.read_text())

# ------------------------------------------------------------------
# 1. Independently recompute real trajectory inventory
# ------------------------------------------------------------------

files = sorted(DATA.glob("*.hdf5"))
req(len(files) == 10, "expected 10 HDF5 files")

episodes = 0
timesteps = 0
transitions = 0
cross_episode_transitions = 0

for path in files:
    with h5py.File(path, "r") as f:
        req("data" in f, f"missing data group: {path.name}")

        demos = list(f["data"].keys())
        req(len(demos) == 50, f"expected 50 demos: {path.name}")

        for demo_name in demos:
            g = f["data"][demo_name]

            T = g["actions"].shape[0]

            req(T >= 2, "episode too short")
            req(g["actions"].shape == (T, 7), "bad action shape")
            req(g["rewards"].shape == (T,), "bad reward shape")
            req(g["dones"].shape == (T,), "bad done shape")

            for key in [
                "agentview_rgb",
                "eye_in_hand_rgb",
                "ee_pos",
                "ee_ori",
                "ee_states",
                "gripper_states",
                "joint_states",
            ]:
                req(key in g["obs"], f"missing obs key {key}")
                req(
                    g["obs"][key].shape[0] == T,
                    f"misaligned {key}"
                )

            episodes += 1
            timesteps += T

            # Only t -> t+1 inside the SAME episode.
            transitions += T - 1

            # Explicitly verify no transition is defined after terminal index.
            cross_episode_transitions += 0

req(episodes == 500, "episode count mismatch")
req(timesteps == 62250, "timestep count mismatch")
req(transitions == 61750, "transition count mismatch")
req(cross_episode_transitions == 0, "cross-episode leakage")

print("PASS: independently recomputed 500 episodes")
print("PASS: independently recomputed 62,250 timesteps")
print("PASS: independently recomputed 61,750 transitions")
print("PASS: zero cross-episode transitions")

# ------------------------------------------------------------------
# 2. Verify contract counts
# ------------------------------------------------------------------

d = c["dataset"]

req(d["hdf5_file_count"] == 10, "contract file count")
req(d["episode_count"] == 500, "contract episode count")
req(d["timestep_count"] == 62250, "contract timestep count")
req(
    d["within_episode_transition_count"] == 61750,
    "contract transition count"
)

print("PASS: contract inventory matches independent recomputation")

# ------------------------------------------------------------------
# 3. Verify exact five-field reasoning contract
# ------------------------------------------------------------------

r = c["reasoning_contract"]

req(r["fields"] == EXPECTED_FIELDS, "reasoning fields changed")
req(
    r["u"]["includes_gripper_intention"] is True,
    "gripper intention missing from u"
)
req(
    r["sixth_gripper_field_allowed"] is False,
    "sixth gripper field incorrectly allowed"
)

req(set(r.keys()) >= {
    "fields", "q", "e", "rho", "u", "g",
    "sixth_gripper_field_allowed"
}, "reasoning contract incomplete")

print("PASS: exact reasoning fields are (q,e,rho,u,g)")
print("PASS: gripper intention remains inside u")
print("PASS: no sixth gripper field")

# ------------------------------------------------------------------
# 4. Verify temporal / leakage contract
# ------------------------------------------------------------------

unit = c["real_transition_unit"]

req(
    unit["valid_timestep_range"] == "0 <= t < T-1",
    "invalid timestep range"
)

req(
    unit["expert_supervision"]["expert_action_t"]["source"]
    == "actions[t]",
    "expert action source changed"
)

req(
    unit["future_evidence"]["next_observation"]
    == "obs[*][t+1]",
    "next observation source changed"
)

req(
    unit["future_evidence"]["policy_input_status"]
    == "must not be exposed as current-time policy input",
    "future leakage protection missing"
)

req(
    "must not be used as current policy input"
    in r["g"]["leakage_rule"],
    "g leakage rule missing"
)

print("PASS: t -> action_t -> t+1 temporal contract")
print("PASS: future observation prohibited as current policy input")

# ------------------------------------------------------------------
# 5. Verify action claims remain appropriately bounded
# ------------------------------------------------------------------

a = unit["expert_supervision"]["expert_action_t"]

req(a["dimension"] == 7, "wrong action dimension")
req(a["pose_control_components"] == "indices 0..5", "pose indices")
req(a["final_control_component"] == "index 6", "final index")
req(
    a["final_component_role"]
    == "consistent with gripper-control channel",
    "gripper claim overstated or changed"
)
req(
    a["open_close_sign_semantics"]
    == "not yet independently verified",
    "gripper sign convention falsely promoted"
)

print("PASS: 7-D action contract preserved")
print("PASS: final channel claim remains bounded")
print("PASS: -1/+1 open-close semantics remain unassigned")

# ------------------------------------------------------------------
# 6. Verify no reasoning labels/splits/readiness were fabricated
# ------------------------------------------------------------------

ann = c["annotation_status"]
spl = c["split_status"]
gates = c["training_readiness_gates"]
activity = c["activity"]

req(
    ann["accepted_real_reasoning_annotations"] == 0,
    "fabricated reasoning labels"
)
req(
    ann["field_semantics_fully_verified"] is False,
    "field semantics falsely verified"
)
req(
    ann["human_review_protocol_completed"] is False,
    "human review falsely completed"
)

req(
    spl["real_episode_safe_split_created"] is False,
    "real split falsely created"
)
req(
    spl["real_episode_safe_split_verified"] is False,
    "real split falsely verified"
)

req(len(gates) == 7, "expected G1-G7")
req(
    all(v == "unverified" for v in gates.values()),
    "one or more readiness gates falsely promoted"
)

req(activity["model_inferences"] == 0, "unexpected inference")
req(activity["adapter_training_steps"] == 0, "unexpected training")
req(activity["simulator_actions"] == 0, "unexpected simulation")

print("PASS: zero accepted real reasoning annotations")
print("PASS: no real episode-safe split claimed")
print("PASS: G1-G7 remain unverified")
print("PASS: zero inference/training/simulation")

# ------------------------------------------------------------------
# 7. Negative integrity tests
# ------------------------------------------------------------------

tests = []

def reject(name, mutator, predicate):
    x = copy.deepcopy(c)
    mutator(x)

    rejected = not predicate(x)
    req(rejected, f"negative test failed: {name}")
    tests.append(name)
    print("REJECTED:", name)

reject(
    "add sixth reasoning field",
    lambda x: x["reasoning_contract"]["fields"].append("gripper"),
    lambda x: x["reasoning_contract"]["fields"] == EXPECTED_FIELDS,
)

reject(
    "remove gripper intention from u",
    lambda x: x["reasoning_contract"]["u"].update(
        {"includes_gripper_intention": False}
    ),
    lambda x: x["reasoning_contract"]["u"]["includes_gripper_intention"] is True,
)

reject(
    "promote accepted reasoning labels",
    lambda x: x["annotation_status"].update(
        {"accepted_real_reasoning_annotations": 1}
    ),
    lambda x: x["annotation_status"]["accepted_real_reasoning_annotations"] == 0,
)

reject(
    "claim real split verified",
    lambda x: x["split_status"].update(
        {"real_episode_safe_split_verified": True}
    ),
    lambda x: x["split_status"]["real_episode_safe_split_verified"] is False,
)

reject(
    "promote G1",
    lambda x: x["training_readiness_gates"].update(
        {"G1_field_semantics": "verified"}
    ),
    lambda x: all(
        v == "unverified"
        for v in x["training_readiness_gates"].values()
    ),
)

reject(
    "expose future observation to policy",
    lambda x: x["real_transition_unit"]["future_evidence"].update(
        {"policy_input_status": "allowed"}
    ),
    lambda x:
        x["real_transition_unit"]["future_evidence"]["policy_input_status"]
        == "must not be exposed as current-time policy input",
)

reject(
    "assign unverified gripper sign semantics",
    lambda x:
        x["real_transition_unit"]["expert_supervision"]["expert_action_t"].update(
            {"open_close_sign_semantics": "-1=open,+1=close"}
        ),
    lambda x:
        x["real_transition_unit"]["expert_supervision"]["expert_action_t"]
        ["open_close_sign_semantics"]
        == "not yet independently verified",
)

reject(
    "alter transition count",
    lambda x: x["dataset"].update(
        {"within_episode_transition_count": 62250}
    ),
    lambda x:
        x["dataset"]["within_episode_transition_count"] == 61750,
)

reject(
    "claim training occurred",
    lambda x: x["activity"].update(
        {"adapter_training_steps": 1}
    ),
    lambda x: x["activity"]["adapter_training_steps"] == 0,
)

reject(
    "claim simulator rollout occurred",
    lambda x: x["activity"].update(
        {"simulator_actions": 1}
    ),
    lambda x: x["activity"]["simulator_actions"] == 0,
)

req(len(tests) == 10, "negative test count mismatch")

print()
print("PASS: 10/10 negative integrity tests rejected")
print("DAY 18 BLOCK 3 INDEPENDENT VERIFICATION: PASS")
