from pathlib import Path
import json, hashlib, subprocess
import h5py

DATA = Path.home() / "msc_thesis/data/libero/datasets/libero_spatial"

OUT = Path("outputs/day18/10_real_transition_contract.json")
NOTE = Path("notes/day18_block3_real_transition_contract.md")

EXPECTED_HEAD = "d6c7e5f"

OBS_KEYS = [
    "agentview_rgb",
    "eye_in_hand_rgb",
    "ee_pos",
    "ee_ori",
    "ee_states",
    "gripper_states",
    "joint_states",
]

REASONING_FIELDS = ["q", "e", "rho", "u", "g"]

def req(x,m):
    if not x:
        raise RuntimeError(m)

def git(*a):
    return subprocess.check_output(
        ["git",*a]
    ).decode().strip()

def sha(p):
    return hashlib.sha256(
        Path(p).read_bytes()
    ).hexdigest()

print("="*72)
print("DAY 18 BLOCK 3 — REAL TRANSITION CONTRACT")
print("="*72)

req(git("rev-parse","--short","HEAD")==EXPECTED_HEAD,"bad HEAD")
req(git("rev-parse","--short","origin/main")==EXPECTED_HEAD,"bad origin")
status = set(filter(
    None,
    git(
        "status",
        "--porcelain=v1",
        "--untracked-files=all"
    ).splitlines()
))

allowed = {
    "?? experiments/day18/10_build_real_transition_contract.py",
    "?? outputs/day18/10_real_transition_contract.txt",
    "?? outputs/day18/10_real_transition_contract.json",
    "?? notes/day18_block3_real_transition_contract.md",
}

req(
    status <= allowed,
    "unexpected working-tree changes: "
    + repr(sorted(status - allowed))
)

files=sorted(DATA.glob("*.hdf5"))
req(len(files)==10,"expected 10 HDF5 files")

total_episodes=0
total_steps=0
total_transitions=0

tasks=[]
sample_refs=[]

for path in files:
    with h5py.File(path,"r") as f:
        data=f["data"]

        problem_info=json.loads(data.attrs["problem_info"])
        instruction=problem_info["language_instruction"]

        demos=sorted(
            data.keys(),
            key=lambda x:int(x.split("_")[-1])
        )

        req(len(demos)==50,"expected 50 demos")

        task_steps=0
        task_transitions=0

        for demo_name in demos:
            g=data[demo_name]
            T=g["actions"].shape[0]

            req(T>=2,"episode too short")
            req(g["actions"].shape==(T,7),"bad action shape")
            req(g["rewards"].shape==(T,),"bad rewards")
            req(g["dones"].shape==(T,),"bad dones")

            for k in OBS_KEYS:
                req(k in g["obs"],f"missing {k}")
                req(g["obs"][k].shape[0]==T,f"misaligned {k}")

            total_episodes += 1
            total_steps += T
            total_transitions += T-1

            task_steps += T
            task_transitions += T-1

            # Store only references/metadata, not image arrays.
            if demo_name == "demo_0":
                sample_refs.append({
                    "task_file": path.name,
                    "episode_id": demo_name,
                    "transition_t": 0,
                    "instruction": instruction,
                    "observation_t": {
                        k: {
                            "shape": list(g["obs"][k][0].shape),
                            "dtype": str(g["obs"][k].dtype),
                        }
                        for k in OBS_KEYS
                    },
                    "expert_action_t": {
                        "shape": [7],
                        "dtype": str(g["actions"].dtype),
                    },
                    "next_observation_t_plus_1": {
                        k: {
                            "shape": list(g["obs"][k][1].shape),
                            "dtype": str(g["obs"][k].dtype),
                        }
                        for k in OBS_KEYS
                    },
                    "reasoning_annotation_status":
                        "unreviewed_not_assigned",
                })

        tasks.append({
            "task_file": path.name,
            "language_instruction": instruction,
            "episode_count": len(demos),
            "timestep_count": task_steps,
            "transition_count": task_transitions,
            "sha256": sha(path),
        })

req(total_episodes==500,"episode count mismatch")
req(total_steps==62250,"timestep count mismatch")
req(total_transitions==61750,"transition count mismatch")

contract={
    "schema_version":"day18_block3_real_transition_contract_v1",
    "scheduled_research_date":"2026-10-03",
    "actual_catchup_execution_date":"2026-10-07",
    "starting_commit":EXPECTED_HEAD,

    "dataset":{
        "suite":"libero_spatial",
        "hdf5_file_count":10,
        "episode_count":total_episodes,
        "timestep_count":total_steps,
        "within_episode_transition_count":total_transitions,
        "task_count":10,
    },

    "real_transition_unit":{
        "episode_identity":
            "<task HDF5 filename>::<demo_N>",
        "valid_timestep_range":
            "0 <= t < T-1",

        "inputs_available_at_t":[
            "language_instruction",
            "agentview_rgb_t",
            "eye_in_hand_rgb_t",
            "ee_pos_t",
            "ee_ori_t",
            "ee_states_t",
            "gripper_states_t",
            "joint_states_t",
        ],

        "expert_supervision":{
            "expert_action_t":{
                "source":"actions[t]",
                "dimension":7,
                "pose_control_components":"indices 0..5",
                "final_control_component":"index 6",
                "final_component_role":
                    "consistent with gripper-control channel",
                "open_close_sign_semantics":
                    "not yet independently verified",
            }
        },

        "future_evidence":{
            "next_observation":
                "obs[*][t+1]",
            "availability":
                "offline supervision/evaluation only",
            "policy_input_status":
                "must not be exposed as current-time policy input",
        },

        "outcome_fields":{
            "reward_t":"rewards[t]",
            "done_t":"dones[t]",
        },
    },

    "reasoning_contract":{
        "fields":REASONING_FIELDS,

        "q":{
            "meaning":"current subtask/stage",
            "source_status":"requires semantic annotation/review",
        },

        "e":{
            "meaning":"target entity",
            "source_status":"requires semantic grounding/review",
        },

        "rho":{
            "meaning":"spatial relation",
            "source_status":
                "requires coordinate-frame and semantic review",
        },

        "u":{
            "meaning":"action intention",
            "includes_gripper_intention":True,
            "source_status":
                "may be grounded against expert_action_t but requires reviewed semantic annotation",
        },

        "g":{
            "meaning":"expected resulting state",
            "source_status":
                "may be reviewed against future observation/outcome evidence",
            "leakage_rule":
                "future observation may supervise or evaluate g but must not be used as current policy input",
        },

        "sixth_gripper_field_allowed":False,
    },

    "annotation_status":{
        "accepted_real_reasoning_annotations":0,
        "field_semantics_fully_verified":False,
        "human_review_protocol_completed":False,
    },

    "split_status":{
        "real_episode_safe_split_created":False,
        "real_episode_safe_split_verified":False,
    },

    "training_readiness_gates":{
        "G1_field_semantics":"unverified",
        "G2_ground_truth_annotations":"unverified",
        "G3_leakage_safe_splits":"unverified",
        "G4_native_training_loss":"unverified",
        "G5_parameter_isolation":"unverified",
        "G6_controls_and_metrics":"unverified",
        "G7_compute_and_safety":"unverified",
    },

    "activity":{
        "model_inferences":0,
        "adapter_training_steps":0,
        "simulator_actions":0,
    },

    "tasks":tasks,
    "representative_transition_references":sample_refs,
}

OUT.parent.mkdir(parents=True,exist_ok=True)
OUT.write_text(
    json.dumps(contract,indent=2,sort_keys=True)+"\n"
)

note="""# Day 18 Block 3 — Real Transition Contract

**Scheduled research date:** October 3, 2026.

**Catch-up execution:** October 7, 2026.

**Starting checkpoint:** `d6c7e5f`.

## Verified transition inventory

The locally verified LIBERO-Spatial demonstrations contain:

- 10 task files;
- 500 real demonstration episodes;
- 62,250 recorded timesteps;
- 61,750 valid within-episode one-step transitions.

For an episode of length `T`, valid transition indices are:

`0 <= t < T-1`

Each transition therefore links:

`observation_t -> expert_action_t -> observation_(t+1)`

without crossing episode boundaries.

## Current-time observation

The verified current observation contains:

- agent-view RGB;
- eye-in-hand RGB;
- end-effector position;
- end-effector orientation;
- end-effector state;
- gripper state;
- joint state.

The task language instruction is stored at task-file level.

## Expert action

The recorded expert action is seven-dimensional.

Indices 0–5 correspond to the OSC pose-control portion.

Index 6 is the preserved final control channel consistent
with gripper control.

The exact `-1/+1` open/close sign convention remains
unverified and must not yet be assigned.

## Reasoning representation

The thesis representation remains exactly:

`(q, e, rho, u, g)`

where:

- `q`: current subtask/stage;
- `e`: target entity;
- `rho`: spatial relation;
- `u`: action intention, including gripper intention;
- `g`: expected resulting state.

Gripper intention is not a sixth reasoning field.

## Future-state leakage rule

`observation_(t+1)` may be used offline to supervise,
review, or evaluate the expected-state field `g`.

It must not be provided to the policy as part of the
current-time observation at timestep `t`.

## Current scientific limitation

The dataset now provides real expert trajectory evidence,
but no real five-field reasoning annotation has yet been
accepted.

G1–G7 therefore remain unverified.

No model inference, adapter training or simulator rollout
was performed during this contract construction.
"""

NOTE.write_text(note)

print("PASS: 500 real episodes")
print("PASS: 62,250 recorded timesteps")
print("PASS: 61,750 within-episode transitions")
print("PASS: observation_t/action_t/observation_t+1 alignment")
print("PASS: five-field reasoning contract preserved")
print("PASS: gripper intention remains inside u")
print("PASS: future-state leakage rule established")
print("PASS: accepted real reasoning annotations remain 0")
print("PASS: G1-G7 remain unverified")
print("PASS: zero inference/training/simulation")
print("DAY 18 BLOCK 3 REAL TRANSITION CONTRACT: PASS")
