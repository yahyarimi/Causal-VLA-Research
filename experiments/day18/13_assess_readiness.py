from pathlib import Path
import json
import subprocess
import h5py

DATA = Path.home() / "msc_thesis/data/libero/datasets/libero_spatial"

PLAN = Path("outputs/day18/05_demo_acquisition_plan.json")
EPISODES = Path("outputs/day18/07_real_episode_audit.json")
SEMANTICS = Path("outputs/day18/08_action_semantics_audit.json")
CONTRACT = Path("outputs/day18/10_real_transition_contract.json")

OUT = Path("outputs/day18/13_readiness_assessment.json")

EXPECTED_HEAD = "2832d7a"
HF_REVISION = "f13aa24a3da8c43c7225569f28c562979fa0e35a"

def req(x, msg):
    if not x:
        raise RuntimeError(msg)

def git(*args):
    return subprocess.check_output(
        ["git", *args]
    ).decode().strip()

print("=" * 72)
print("DAY 18 BLOCK 4 — READINESS ASSESSMENT")
print("=" * 72)

req(
    git("rev-parse", "--short", "HEAD") == EXPECTED_HEAD,
    "unexpected HEAD"
)
req(
    git("rev-parse", "--short", "origin/main") == EXPECTED_HEAD,
    "unexpected origin/main"
)

# No tracked modifications should pre-exist.
req(git("diff", "--name-only") == "", "pre-existing tracked modifications")
req(
    git("diff", "--cached", "--name-only") == "",
    "pre-existing staged modifications"
)

plan = json.loads(PLAN.read_text())
episodes = json.loads(EPISODES.read_text())
semantics = json.loads(SEMANTICS.read_text())
contract = json.loads(CONTRACT.read_text())

req(
    plan["remote_source"]["repo_revision"] == HF_REVISION,
    "remote revision mismatch"
)

req(len(plan["matching_remote_files"]) == 10, "remote file count")

req(
    episodes["summary"]["total_episode_count"] == 500,
    "episode count mismatch"
)
req(
    episodes["summary"]["total_timestep_count"] == 62250,
    "timestep count mismatch"
)

req(
    contract["dataset"]["within_episode_transition_count"] == 61750,
    "transition count mismatch"
)

req(
    contract["reasoning_contract"]["fields"]
    == ["q", "e", "rho", "u", "g"],
    "five-field contract changed"
)

req(
    contract["reasoning_contract"]["u"]
    ["includes_gripper_intention"] is True,
    "gripper intention missing from u"
)

req(
    contract["reasoning_contract"]
    ["sixth_gripper_field_allowed"] is False,
    "sixth field incorrectly allowed"
)

req(
    contract["annotation_status"]
    ["accepted_real_reasoning_annotations"] == 0,
    "reasoning labels falsely accepted"
)

req(
    contract["split_status"]
    ["real_episode_safe_split_created"] is False,
    "real split falsely created"
)

req(
    contract["split_status"]
    ["real_episode_safe_split_verified"] is False,
    "real split falsely verified"
)

req(
    sorted(
        semantics["last_action_dimension_unique_values"]
    ) == [-1.0, 1.0],
    "unexpected final action values"
)

files = sorted(DATA.glob("*.hdf5"))

req(len(files) == 10, "local HDF5 count mismatch")

total_bytes = sum(p.stat().st_size for p in files)

req(
    total_bytes == 6237050764,
    "local dataset byte count mismatch"
)

gates = {
    "G1_field_semantics": {
        "status": "unverified",
        "evidence_available": [
            "exact five-field schema (q,e,rho,u,g) defined",
            "real transition contract defined",
            "gripper intention constrained to u",
        ],
        "blocking_requirement": (
            "operational field-labeling semantics must be validated "
            "on real trajectories, including unresolved gripper "
            "open/close sign convention"
        ),
    },

    "G2_ground_truth_annotations": {
        "status": "unverified",
        "evidence_available": [
            "500 real demonstration episodes available",
            "61,750 valid real transitions available",
        ],
        "blocking_requirement": (
            "accepted reviewed real (q,e,rho,u,g) annotations "
            "are currently zero"
        ),
    },

    "G3_leakage_safe_splits": {
        "status": "unverified",
        "evidence_available": [
            "episode identity is explicitly defined",
            "cross-episode transition construction is prohibited",
        ],
        "blocking_requirement": (
            "real episode-level train/validation/test split "
            "has not yet been created and independently verified"
        ),
    },

    "G4_native_training_loss": {
        "status": "unverified",
        "evidence_available": [
            "real action and observation supervision is available",
        ],
        "blocking_requirement": (
            "native learned-adapter training loss path has not "
            "been verified on the real-data pipeline"
        ),
    },

    "G5_parameter_isolation": {
        "status": "unverified",
        "evidence_available": [],
        "blocking_requirement": (
            "a native training run must verify that only intended "
            "trainable parameters update"
        ),
    },

    "G6_controls_and_metrics": {
        "status": "unverified",
        "evidence_available": [
            "real transition inventory is now measurable",
        ],
        "blocking_requirement": (
            "real-data reasoning/action evaluation controls and "
            "metrics have not yet been executed"
        ),
    },

    "G7_compute_and_safety": {
        "status": "unverified",
        "evidence_available": [
            "Day 18 performed zero model inference, training, "
            "and simulator rollout"
        ],
        "blocking_requirement": (
            "training/rollout compute procedure and safety checks "
            "must be verified before full experiments"
        ),
    },
}

req(len(gates) == 7, "expected G1-G7")
req(
    all(v["status"] == "unverified" for v in gates.values()),
    "readiness gate incorrectly promoted"
)

assessment = {
    "schema_version": "day18_block4_readiness_assessment_v1",
    "scheduled_research_date": "2026-10-03",
    "actual_catchup_execution_date": "2026-10-07",
    "starting_commit": EXPECTED_HEAD,

    "day18_verified_evidence": {
        "remote_dataset_revision": HF_REVISION,
        "local_hdf5_file_count": 10,
        "local_dataset_bytes": total_bytes,
        "task_count": 10,
        "demonstration_episode_count": 500,
        "recorded_timestep_count": 62250,
        "within_episode_transition_count": 61750,
        "episode_length_min": 75,
        "episode_length_max": 197,
        "terminal_reward_1_count": 500,
        "terminal_done_1_count": 500,
        "action_dimension": 7,
        "controller": "OSC_POSE",
        "final_action_values": [-1.0, 1.0],
        "final_action_role":
            "consistent with gripper-control channel",
        "gripper_open_close_sign_semantics":
            "not yet independently verified",
        "reasoning_fields": ["q", "e", "rho", "u", "g"],
        "accepted_real_reasoning_annotations": 0,
        "real_episode_safe_split_created": False,
        "real_episode_safe_split_verified": False,
        "h5py_version": h5py.__version__,
    },

    "readiness_gates": gates,

    "day18_activity": {
        "dataset_download_performed": True,
        "package_install_performed": True,
        "installed_package": "h5py",
        "model_inferences": 0,
        "adapter_training_steps": 0,
        "simulator_actions": 0,
    },

    "day18_decision": {
        "real_data_pipeline_progressed": True,
        "training_ready": False,
        "reason":
            "all seven readiness gates remain unverified",
    },
}

OUT.parent.mkdir(parents=True, exist_ok=True)

OUT.write_text(
    json.dumps(
        assessment,
        indent=2,
        sort_keys=True
    ) + "\n"
)

print("PASS: source revision pinned")
print("PASS: 10 local HDF5 files / 6,237,050,764 bytes")
print("PASS: 500 real demonstrations")
print("PASS: 62,250 timesteps")
print("PASS: 61,750 within-episode transitions")
print("PASS: exact reasoning schema (q,e,rho,u,g)")
print("PASS: zero accepted real reasoning annotations")
print("PASS: no real split claimed")
print("PASS: G1-G7 remain unverified")
print("PASS: training readiness = FALSE")
print("DAY 18 BLOCK 4 READINESS ASSESSMENT: PASS")
