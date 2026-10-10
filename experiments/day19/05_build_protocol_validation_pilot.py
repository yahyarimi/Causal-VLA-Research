from pathlib import Path
import hashlib
import json
import math
import subprocess

import h5py
import numpy as np
from PIL import Image

DATA = Path.home() / "msc_thesis/data/libero/datasets/libero_spatial"

# Images / packet files stay outside Git.
PILOT_ROOT = Path.home() / "msc_thesis/data/day19_annotation_pilot"

PROTOCOL = Path(
    "outputs/day19/03_five_field_annotation_protocol.json"
)

OUT_JSON = Path(
    "outputs/day19/05_protocol_validation_pilot_manifest.json"
)

OUT_NOTE = Path(
    "notes/day19_block3_protocol_validation_pilot.md"
)

EXPECTED_HEAD = "ec0ce25"
FIELDS = ["q", "e", "rho", "u", "g"]
FRACTIONS = [0.20, 0.50, 0.80]

OBS_NUMERIC_KEYS = [
    "ee_pos",
    "ee_ori",
    "ee_states",
    "gripper_states",
    "joint_states",
]

def req(cond, msg):
    if not cond:
        raise RuntimeError(msg)

def git(*args):
    return subprocess.check_output(
        ["git", *args]
    ).decode().strip()

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()

def to_list(x):
    return np.asarray(x).tolist()

print("=" * 72)
print("DAY 19 BLOCK 3 — REAL-TRANSITION PROTOCOL VALIDATION PILOT")
print("=" * 72)

# ---------------------------------------------------------
# 1. Repository / protocol gate
# ---------------------------------------------------------

req(
    git("rev-parse", "--short", "HEAD") == EXPECTED_HEAD,
    "unexpected HEAD"
)

req(
    git("rev-parse", "--short", "origin/main") == EXPECTED_HEAD,
    "unexpected origin/main"
)

status = set(filter(
    None,
    git(
        "status",
        "--porcelain=v1",
        "--untracked-files=all"
    ).splitlines()
))

allowed = {
    "?? experiments/day19/05_build_protocol_validation_pilot.py",
    "?? outputs/day19/05_protocol_validation_pilot_manifest.json",
    "?? outputs/day19/05_protocol_validation_pilot.txt",
    "?? notes/day19_block3_protocol_validation_pilot.md",
}

req(
    status <= allowed,
    "unexpected working-tree changes: "
    + repr(sorted(status - allowed))
)

protocol = json.loads(PROTOCOL.read_text())

req(
    protocol["global_rules"]["reasoning_fields"] == FIELDS,
    "protocol schema changed"
)

req(
    protocol["annotation_counts"]["candidate_real_annotations"] == 0,
    "candidate annotations already exist"
)

req(
    protocol["annotation_counts"]["accepted_real_annotations"] == 0,
    "accepted annotations already exist"
)

req(
    all(
        v == "unverified"
        for v in protocol[
            "gate_status_after_block2_definition"
        ].values()
    ),
    "gate already promoted"
)

# ---------------------------------------------------------
# 2. Dataset inventory
# ---------------------------------------------------------

files = sorted(DATA.glob("*.hdf5"))
req(len(files) == 10, "expected 10 HDF5 files")

PILOT_ROOT.mkdir(parents=True, exist_ok=True)

packets = []
task_summary = []

# ---------------------------------------------------------
# 3. Deterministic temporal-coverage pilot
# ---------------------------------------------------------

for task_index, path in enumerate(files):
    with h5py.File(path, "r") as f:
        data = f["data"]

        info = json.loads(data.attrs["problem_info"])
        instruction = info["language_instruction"]

        demos = sorted(
            data.keys(),
            key=lambda x: int(x.split("_")[-1])
        )

        req(len(demos) == 50, "expected 50 demos per task")

        # Use one fixed real episode per task for this first protocol pilot.
        demo_name = "demo_0"
        req(demo_name in data, f"{demo_name} missing")

        g = data[demo_name]
        T = g["actions"].shape[0]

        req(T >= 5, "pilot episode too short")
        req(g["actions"].shape == (T, 7), "bad action shape")

        # Fractions are temporal coverage points only.
        # They are NOT stage labels.
        indices = []

        for frac in FRACTIONS:
            t = int(math.floor((T - 2) * frac))
            t = max(0, min(t, T - 2))
            indices.append(t)

        req(
            len(set(indices)) == len(indices),
            "pilot indices unexpectedly duplicated"
        )

        task_packet_ids = []

        for temporal_slot, (frac, t) in enumerate(
            zip(FRACTIONS, indices),
            start=1
        ):
            packet_id = (
                f"task{task_index:02d}_"
                f"{demo_name}_"
                f"slot{temporal_slot}_"
                f"t{t:04d}"
            )

            packet_dir = PILOT_ROOT / packet_id
            packet_dir.mkdir(parents=True, exist_ok=True)

            # -------------------------------------------------
            # 3a. Export raw stored RGB arrays without semantic
            #     interpretation or geometric transformation.
            # -------------------------------------------------

            image_specs = {
                "agentview_t":
                    g["obs"]["agentview_rgb"][t],
                "eye_in_hand_t":
                    g["obs"]["eye_in_hand_rgb"][t],
                "agentview_t_plus_1":
                    g["obs"]["agentview_rgb"][t + 1],
                "eye_in_hand_t_plus_1":
                    g["obs"]["eye_in_hand_rgb"][t + 1],
            }

            image_manifest = {}

            for name, arr in image_specs.items():
                arr = np.asarray(arr)

                req(
                    arr.shape == (128, 128, 3),
                    f"unexpected image shape {arr.shape}"
                )

                req(
                    arr.dtype == np.uint8,
                    f"unexpected image dtype {arr.dtype}"
                )

                image_path = packet_dir / f"{name}.png"

                Image.fromarray(arr).save(image_path)

                image_manifest[name] = {
                    "path": str(image_path),
                    "shape": list(arr.shape),
                    "dtype": str(arr.dtype),
                    "sha256": sha256_file(image_path),
                    "export_rule":
                        "stored array exported as-is; no semantic "
                        "interpretation or geometric transformation",
                }

            # -------------------------------------------------
            # 3b. Numeric current / next observations
            # -------------------------------------------------

            obs_t = {}
            obs_t1 = {}

            for key in OBS_NUMERIC_KEYS:
                req(key in g["obs"], f"missing {key}")

                obs_t[key] = to_list(
                    g["obs"][key][t]
                )

                obs_t1[key] = to_list(
                    g["obs"][key][t + 1]
                )

            action = to_list(g["actions"][t])

            req(len(action) == 7, "expected 7-D action")

            packet = {
                "packet_schema":
                    "day19_real_transition_evidence_packet_v1",

                "packet_id":
                    packet_id,

                "task_file":
                    path.name,

                "task_index":
                    task_index,

                "language_instruction":
                    instruction,

                "episode_id":
                    demo_name,

                "episode_length":
                    T,

                "t":
                    t,

                "t_plus_1":
                    t + 1,

                "normalized_temporal_sampling_fraction":
                    frac,

                "temporal_sampling_interpretation":
                    "coverage position only; not a semantic stage label",

                "current_observation_t": {
                    "numeric":
                        obs_t,
                    "images": {
                        "agentview":
                            image_manifest["agentview_t"],
                        "eye_in_hand":
                            image_manifest["eye_in_hand_t"],
                    },
                },

                "expert_action_t": {
                    "values":
                        action,
                    "dimension":
                        7,
                    "pose_component_indices":
                        [0, 1, 2, 3, 4, 5],
                    "final_control_index":
                        6,
                    "final_control_role":
                        "consistent with gripper-control channel",
                    "open_close_sign_semantics":
                        "unverified",
                },

                "next_observation_t_plus_1": {
                    "numeric":
                        obs_t1,
                    "images": {
                        "agentview":
                            image_manifest[
                                "agentview_t_plus_1"
                            ],
                        "eye_in_hand":
                            image_manifest[
                                "eye_in_hand_t_plus_1"
                            ],
                    },
                    "usage_rule":
                        "offline annotation/review evidence only; "
                        "must not be current-time policy input",
                },

                "outcome": {
                    "reward_t":
                        int(g["rewards"][t]),
                    "done_t":
                        int(g["dones"][t]),
                },

                "reasoning_annotation": {
                    "q": None,
                    "e": None,
                    "rho": None,
                    "u": None,
                    "g": None,
                },

                "annotation_status":
                    "evidence_packet_only_not_annotated",

                "accepted_ground_truth":
                    False,
            }

            packet_json = packet_dir / "packet.json"

            packet_json.write_text(
                json.dumps(
                    packet,
                    indent=2,
                    sort_keys=True
                ) + "\n"
            )

            packets.append({
                "packet_id":
                    packet_id,
                "task_file":
                    path.name,
                "instruction":
                    instruction,
                "episode_id":
                    demo_name,
                "t":
                    t,
                "t_plus_1":
                    t + 1,
                "temporal_fraction":
                    frac,
                "packet_json":
                    str(packet_json),
                "packet_json_sha256":
                    sha256_file(packet_json),
                "annotation_status":
                    "evidence_packet_only_not_annotated",
            })

            task_packet_ids.append(packet_id)

        task_summary.append({
            "task_file":
                path.name,
            "instruction":
                instruction,
            "pilot_episode":
                demo_name,
            "episode_length":
                T,
            "pilot_transition_indices":
                indices,
            "packet_ids":
                task_packet_ids,
        })

# ---------------------------------------------------------
# 4. Pilot integrity
# ---------------------------------------------------------

req(len(task_summary) == 10, "expected 10 tasks")
req(len(packets) == 30, "expected 30 packets")

req(
    len({x["packet_id"] for x in packets}) == 30,
    "duplicate packet IDs"
)

req(
    all(
        x["annotation_status"]
        == "evidence_packet_only_not_annotated"
        for x in packets
    ),
    "annotation unexpectedly assigned"
)

# ---------------------------------------------------------
# 5. Machine-readable manifest
# ---------------------------------------------------------

manifest = {
    "schema_version":
        "day19_block3_protocol_validation_pilot_v1",

    "scheduled_research_date":
        "2026-10-04",

    "actual_catchup_execution_date":
        "2026-10-10",

    "starting_commit":
        EXPECTED_HEAD,

    "pilot_purpose":
        "construct real evidence packets to test annotation "
        "protocol applicability without creating reasoning labels",

    "sampling_design": {
        "task_count":
            10,
        "episodes_per_task":
            1,
        "episode_selection":
            "demo_0",
        "transitions_per_episode":
            3,
        "normalized_temporal_fractions":
            FRACTIONS,
        "interpretation":
            "temporal coverage only; fractions do not denote "
            "semantic manipulation stages",
    },

    "pilot_counts": {
        "real_transition_evidence_packets":
            30,
        "candidate_reasoning_annotations":
            0,
        "accepted_reasoning_annotations":
            0,
        "human_reviewed_annotations":
            0,
    },

    "reasoning_schema":
        FIELDS,

    "evidence_boundaries": {
        "task_instruction":
            "task-level context only",
        "observation_t":
            "current-time evidence",
        "expert_action_t":
            "offline expert-action evidence",
        "observation_t_plus_1":
            "offline review evidence only",
        "reward_done":
            "offline outcome evidence",
    },

    "integrity_rules": {
        "no_task_text_as_timestep_label":
            True,
        "no_future_observation_as_policy_input":
            True,
        "no_sixth_gripper_field":
            True,
        "gripper_intention_inside_u":
            True,
        "gripper_sign_semantics_verified":
            False,
        "no_reasoning_labels_assigned":
            True,
    },

    "gate_status_after_pilot_construction": {
        "G1_field_semantics":
            "unverified",
        "G2_ground_truth_annotations":
            "unverified",
        "G3_leakage_safe_splits":
            "unverified",
        "G4_native_training_loss":
            "unverified",
        "G5_parameter_isolation":
            "unverified",
        "G6_controls_and_metrics":
            "unverified",
        "G7_compute_and_safety":
            "unverified",
    },

    "training_ready":
        False,

    "activity": {
        "model_inferences":
            0,
        "training_steps":
            0,
        "simulator_actions":
            0,
    },

    "task_summary":
        task_summary,

    "packets":
        packets,
}

OUT_JSON.write_text(
    json.dumps(
        manifest,
        indent=2,
        sort_keys=True
    ) + "\n"
)

# ---------------------------------------------------------
# 6. Human-readable note
# ---------------------------------------------------------

note = """# Day 19 Block 3 — Real-Transition Protocol Validation Pilot

**Scheduled research date:** October 4, 2026.

**Actual catch-up execution:** October 10, 2026.

**Starting checkpoint:** `ec0ce25`.

## Purpose

This block constructs real LIBERO evidence packets for testing the
five-field semantic annotation protocol.

It does **not** generate or accept reasoning labels.

## Pilot design

The pilot uses all 10 LIBERO-Spatial task files.

For this first controlled protocol test:

- one fixed real episode (`demo_0`) is selected per task;
- three transitions are selected from each episode;
- sampling locations are approximately 20%, 50%, and 80% through
  the episode;
- therefore 30 real transition evidence packets are produced.

These positions provide temporal coverage only.

They must not be interpreted as approach/grasp/transport/place
stage labels.

## Evidence packet contents

Each packet contains:

- task-level language instruction;
- current agent-view image;
- current eye-in-hand image;
- current end-effector state;
- current gripper state;
- current joint state;
- the recorded 7-D expert action;
- next-step observations;
- reward and done values;
- provenance information and hashes.

The RGB arrays are exported as stored in the HDF5 files without
semantic interpretation or geometric transformation.

## Annotation state

Every reasoning field remains unset:

`q = null`

`e = null`

`rho = null`

`u = null`

`g = null`

Therefore these are evidence packets, not annotations.

Candidate annotations: **0**.

Accepted annotations: **0**.

Human-reviewed annotations: **0**.

## Integrity rules

The language instruction remains task-level context only.

Temporal sampling position is not a semantic stage label.

The next observation is offline review evidence only and cannot
become current policy input.

Gripper intention remains inside `u`.

No sixth reasoning field is permitted.

The raw `-1/+1` final action channel is not mapped to open/close
because that sign convention remains unresolved.

## Readiness

G1–G7 remain **UNVERIFIED** after packet construction.

Training readiness remains **FALSE**.

No model inference, training, or simulator rollout occurred.
"""

OUT_NOTE.write_text(note)

print("PASS: all 10 LIBERO-Spatial tasks included")
print("PASS: one real demo selected per task")
print("PASS: 3 temporal-coverage transitions per task")
print("PASS: 30 real transition evidence packets created")
print("PASS: current and next RGB evidence exported")
print("PASS: numeric observation/action evidence exported")
print("PASS: temporal fractions NOT treated as stage labels")
print("PASS: q,e,rho,u,g all remain unset")
print("PASS: zero candidate reasoning annotations")
print("PASS: zero accepted reasoning annotations")
print("PASS: future-state leakage boundary preserved")
print("PASS: gripper intention remains inside u")
print("PASS: gripper sign convention remains unresolved")
print("PASS: G1-G7 remain unverified")
print("PASS: training readiness remains FALSE")
print("PASS: zero inference/training/simulation")
print("DAY 19 BLOCK 3 PILOT EVIDENCE CONSTRUCTION: PASS")
