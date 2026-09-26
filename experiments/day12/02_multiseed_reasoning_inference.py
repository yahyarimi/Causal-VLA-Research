"""
September 27 — Block 2

Additional fixed-noise replication of reasoning-conditioned
pretrained SmolVLA inference.

Two additional noise seeds:
    20260925
    20260926

Five archived LIBERO-Spatial task-0 states.

Thirteen conditions per seed/state:
    factual
    five semantic interventions
    original paraphrase
    five token-matched surface controls
    factual repeat

Complete group results are saved atomically.

Use --resume to reuse already completed groups after
validating their metadata and saved action vectors.

No simulator actions are executed.
"""

import argparse
import hashlib
import json
import sys
import time

from pathlib import Path

import numpy as np
import torch


# ============================================================
# Paths
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

HOME = Path.home()

sys.path.insert(0, str(ROOT))

CHECKPOINT = (
    HOME / "msc_thesis/checkpoints/smolvla_libero"
)

BACKBONE = (
    HOME / "msc_thesis/checkpoints/smolvlm_backbone_assets"
)

RUNTIME = (
    HOME / "msc_thesis/checkpoints/smolvla_cpu_processors"
)

OBS_DIR = (
    ROOT / "outputs/day10/multistate_observations"
)

DAY11 = ROOT / "outputs/day11"

OUTPUT = ROOT / "outputs/day12"

OUTPUT.mkdir(parents=True, exist_ok=True)

SCHEMA_VERSION = "day12_multiseed_v1"

ALL_SEEDS = [20260925, 20260926]

ALL_STATES = list(range(5))

torch.set_num_threads(4)


# ============================================================
# Imports
# ============================================================

from src.reasoning.reasoning_state import (
    ReasoningValue,
    apply_intervention,
    compose_reasoning_conditioned_task,
)

from src.reasoning.libero_task0_conditions import (
    FACTUAL_CONDITION,
    FACTUAL_REASONING,
    INTERVENTIONS,
    INSTRUCTION,
)

from lerobot.configs.policies import PreTrainedConfig

from lerobot.envs import (
    make_env_pre_post_processors,
    preprocess_observation,
)

from lerobot.envs.configs import LiberoEnv

from lerobot.policies.factory import (
    make_pre_post_processors,
)

from lerobot.policies.smolvla.modeling_smolvla import (
    SmolVLAPolicy,
)


# ============================================================
# Helpers
# ============================================================

def sha256_array(value):
    value = np.ascontiguousarray(value)

    return hashlib.sha256(
        value.tobytes()
    ).hexdigest()


def action_array(value):
    result = np.asarray(value, dtype=np.float32)

    if result.shape != (7,):
        raise ValueError(
            f"Unexpected action shape: {result.shape}"
        )

    if not np.isfinite(result).all():
        raise ValueError("Non-finite action.")

    return result


def action_metrics(reference, candidate):
    difference = (
        action_array(candidate).astype(np.float64)
        -
        action_array(reference).astype(np.float64)
    )

    return {
        "action_l2":
            float(np.linalg.norm(difference)),

        "translation_l2":
            float(np.linalg.norm(difference[:3])),

        "rotation_l2":
            float(np.linalg.norm(difference[3:6])),

        "gripper_abs_difference":
            float(abs(difference[6])),
    }


def save_json_atomic(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")

    temporary.write_text(
        json.dumps(value, indent=2) + "\n",
        encoding="utf-8",
    )

    temporary.replace(path)


def group_path(seed, state_id):
    return OUTPUT / (
        f"multiseed_seed{seed}_state{state_id:02d}.json"
    )


# ============================================================
# Command-line arguments
# ============================================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--seed",
    choices=["all", "20260925", "20260926"],
    default="all",
)

parser.add_argument(
    "--state",
    choices=["all", "0", "1", "2", "3", "4"],
    default="all",
)

parser.add_argument(
    "--resume",
    action="store_true",
)

args = parser.parse_args()

requested_seeds = (
    ALL_SEEDS
    if args.seed == "all"
    else [int(args.seed)]
)

requested_states = (
    ALL_STATES
    if args.state == "all"
    else [int(args.state)]
)


# ============================================================
# Archived reference evidence
# ============================================================

def load_json(filename):
    return json.loads(
        (DAY11 / filename).read_text(
            encoding="utf-8"
        )
    )


block3 = load_json(
    "multistate_reasoning_sensitivity.json"
)

preflight = load_json(
    "reasoning_interface_preflight_v2.json"
)

token_audit = load_json(
    "reasoning_tokenization_audit_v2.json"
)

surface_audit = load_json(
    "extended_paraphrase_candidate_audit.json"
)


if not preflight["aggregate"]["all_interventions_valid"]:
    raise RuntimeError("Reasoning preflight did not pass.")

if not token_audit["aggregate"][
    "all_reasoning_interventions_visible_in_token_sequence"
]:
    raise RuntimeError("Tokenization audit did not pass.")


reference_states = {
    int(item["state_id"]): item
    for item in block3["state_summaries"]
}


# ============================================================
# Build all conditions from validated source definitions
# ============================================================

conditions = [
    {
        "id": "factual_reasoning",
        "kind": "factual",
        "field": None,
        "text": FACTUAL_CONDITION.model_task_text(),
    }
]


for specification in INTERVENTIONS:

    reasoning = apply_intervention(
        FACTUAL_REASONING,
        specification,
    )

    conditions.append(
        {
            "id": specification.name,
            "kind": specification.kind,
            "field": specification.field,
            "text": compose_reasoning_conditioned_task(
                INSTRUCTION,
                reasoning,
            ),
        }
    )


SURFACE_SPECS = [
    ("surface_q_advance", "q_t", "advance"),
    (
        "surface_u_advance_gripper_open",
        "u_t",
        "advance gripper open",
    ),
    (
        "surface_g_prepared_grasp",
        "g_t",
        "prepared grasp",
    ),
    (
        "surface_g_ready_gripping",
        "g_t",
        "ready gripping",
    ),
    (
        "surface_g_grasp_ready",
        "g_t",
        "grasp ready",
    ),
]


for condition_id, field, surface_text in SURFACE_SPECS:

    original_value = getattr(
        FACTUAL_REASONING,
        field,
    )

    reasoning = FACTUAL_REASONING.replace_field(
        field,
        ReasoningValue(
            concept_id=original_value.concept_id,
            text=surface_text,
        ),
    )

    if (
        reasoning.semantic_hash()
        != FACTUAL_REASONING.semantic_hash()
    ):
        raise RuntimeError(
            f"Surface condition changed semantic ID: {condition_id}"
        )

    conditions.append(
        {
            "id": condition_id,
            "kind": "surface_control",
            "field": field,
            "text": compose_reasoning_conditioned_task(
                INSTRUCTION,
                reasoning,
            ),
        }
    )


conditions.append(
    {
        "id": "factual_reasoning_repeat",
        "kind": "repeat_control",
        "field": None,
        "text": FACTUAL_CONDITION.model_task_text(),
    }
)


assert len(conditions) == 13

assert len({c["id"] for c in conditions}) == 13

assert sum(c["kind"] == "semantic" for c in conditions) == 5


# Check against archived compact preflight.
archived_condition_texts = {
    "factual_reasoning":
        preflight["factual_condition"]["model_task_text"]
}

for record in preflight["intervention_records"]:
    archived_condition_texts[
        record["intervention"]["name"]
    ] = record["condition"]["model_task_text"]


for condition in conditions:

    if condition["id"] in archived_condition_texts:

        assert (
            condition["text"]
            ==
            archived_condition_texts[condition["id"]]
        ), f"Archived prompt mismatch: {condition['id']}"

    assert condition["text"].startswith(INSTRUCTION)


# ============================================================
# Expected language-token fingerprints
# ============================================================

expected_token_hashes = {}

for record in token_audit["records"]:

    expected_token_hashes[
        record["condition_id"]
    ] = record["token_tensor"]["sha256"]


for condition_id, field, surface_text in SURFACE_SPECS:

    matching = [
        item
        for item in surface_audit["records"]
        if (
            item["field"] == field
            and item["candidate_text"] == surface_text
        )
    ]

    if len(matching) != 1:
        raise RuntimeError(
            f"Missing archived surface audit: {condition_id}"
        )

    item = matching[0]

    if not item["minimal_token_control"]:
        raise RuntimeError(
            f"Surface control failed archived audit: {condition_id}"
        )

    expected_token_hashes[condition_id] = item["token_sha256"]


expected_token_hashes["factual_reasoning_repeat"] = (
    expected_token_hashes["factual_reasoning"]
)


# ============================================================
# Observation loading
# ============================================================

def load_observation(state_id):

    path = (
        OBS_DIR / f"task_00_state_{state_id:02d}.npz"
    )

    with np.load(path, allow_pickle=False) as data:

        result = {
            "agentview": data["agentview_image"].copy(),
            "wrist": data["wrist_image"].copy(),
            "position": data["eef_position"].copy(),
            "quaternion": data["eef_quaternion"].copy(),
            "gripper": data["gripper_qpos"].copy(),
            "instruction": str(
                data["task_instruction"].item()
            ),
        }

    fingerprints = {
        key: sha256_array(result[key])
        for key in [
            "agentview",
            "wrist",
            "position",
            "quaternion",
            "gripper",
        ]
    }

    if result["instruction"] != INSTRUCTION:
        raise RuntimeError(
            f"Instruction mismatch in state {state_id}."
        )

    archived = reference_states[state_id]

    if (
        fingerprints["agentview"]
        != archived["agentview_sha256"]
        or fingerprints["wrist"]
        != archived["wrist_sha256"]
    ):
        raise RuntimeError(
            f"Archived observation mismatch: state {state_id}"
        )

    result["fingerprints"] = fingerprints
    result["path"] = str(path)

    return result


# ============================================================
# Model and preprocessors
# ============================================================

print("=" * 76)
print("SEPTEMBER 27 — BLOCK 2")
print("ADDITIONAL FIXED-NOISE REPLICATION")
print("=" * 76)

print("Requested seeds:", requested_seeds)
print("Requested states:", requested_states)
print("Conditions per group:", len(conditions))


config = PreTrainedConfig.from_pretrained(
    str(CHECKPOINT),
    local_files_only=True,
)

config.device = "cpu"
config.load_vlm_weights = False
config.vlm_model_name = str(BACKBONE)


env_config = LiberoEnv(
    task="libero_spatial",
    observation_height=256,
    observation_width=256,
)

env_preprocessor, _ = make_env_pre_post_processors(
    env_config,
    config,
)

preprocessor, postprocessor = make_pre_post_processors(
    config,
    pretrained_path=str(RUNTIME),
)


print("\nLoading pretrained SmolVLA...")

load_start = time.perf_counter()

model = SmolVLAPolicy.from_pretrained(
    str(CHECKPOINT),
    config=config,
    local_files_only=True,
    strict=True,
)

model.eval()

print(
    "Model loading seconds:",
    time.perf_counter() - load_start,
)


def make_batch(observation, task_text):

    raw = {
        "pixels": {
            "image": observation["agentview"],
            "image2": observation["wrist"],
        },
        "robot_state": {
            "eef": {
                "pos": observation["position"][None, :],
                "quat": observation["quaternion"][None, :],
            },
            "gripper": {
                "qpos": observation["gripper"][None, :],
            },
        },
    }

    processed = preprocess_observation(raw)
    processed["task"] = [task_text]

    processed = env_preprocessor(processed)

    return preprocessor(processed)


# ============================================================
# Noise-generation function
# ============================================================

reference_observation = load_observation(0)

reference_batch = make_batch(
    reference_observation,
    FACTUAL_CONDITION.model_task_text(),
)

state_tensor = reference_batch["observation.state"]

noise_shape = (
    state_tensor.shape[0],
    config.chunk_size,
    config.max_action_dim,
)

assert noise_shape == (1, 50, 32)


def generate_noise(seed):

    torch.manual_seed(seed)

    noise = model.model.sample_noise(
        noise_shape,
        state_tensor.device,
    )

    array = (
        noise.detach()
        .cpu()
        .float()
        .contiguous()
        .numpy()
    )

    return noise, array, sha256_array(array)


# First reproduce September 26's original noise fingerprint.
_, _, reference_noise_hash = generate_noise(20260924)

if reference_noise_hash != block3["noise_sha256"]:
    raise RuntimeError(
        "Original seed-20260924 noise fingerprint did not reproduce."
    )

print(
    "\nArchived seed-20260924 noise reproduction: PASS"
)


# ============================================================
# Inference helper
# ============================================================

def infer(batch, noise):

    model.reset()

    start = time.perf_counter()

    with torch.inference_mode():

        with torch.autocast(
            device_type="cpu",
            dtype=torch.bfloat16,
        ):

            normalized = model.select_action(
                batch,
                noise=noise.clone(),
            )

    elapsed = time.perf_counter() - start

    normalized = normalized.float()

    action = (
        postprocessor(normalized)
        .detach()
        .cpu()
        .float()
        .numpy()
        .reshape(-1)
    )

    normalized_action = (
        normalized.detach()
        .cpu()
        .float()
        .numpy()
        .reshape(-1)
    )

    action = action_array(action)

    return action, normalized_action, elapsed


# ============================================================
# Run requested seed/state groups
# ============================================================

new_groups = 0
skipped_groups = 0

for seed in requested_seeds:

    noise, noise_array, noise_hash = generate_noise(seed)

    noise_path = OUTPUT / f"noise_seed_{seed}.npy"

    if noise_path.exists():

        archived_noise = np.load(
            noise_path,
            allow_pickle=False,
        )

        if not np.array_equal(archived_noise, noise_array):
            raise RuntimeError(
                f"Previously archived noise changed: {seed}"
            )

    else:

        np.save(noise_path, noise_array)

    # Independently confirm saved tensor bytes.
    saved_noise = np.load(noise_path, allow_pickle=False)

    assert sha256_array(saved_noise) == noise_hash

    print("\n" + "=" * 76)
    print("NOISE SEED:", seed)
    print("Noise SHA256:", noise_hash)
    print("Noise tensor:", noise_path)
    print("=" * 76)

    for state_id in requested_states:

        observation = load_observation(state_id)

        destination = group_path(seed, state_id)

        # Explicit resume support.
        if destination.exists():

            if not args.resume:
                raise FileExistsError(
                    f"Result exists: {destination}. "
                    "Use --resume to validate and reuse it."
                )

            existing = json.loads(
                destination.read_text(encoding="utf-8")
            )

            existing_records = existing.get("records", [])

            existing_actions = {
                item["condition_id"]: action_array(item["action"])
                for item in existing_records
            }

            expected_ids = {item["id"] for item in conditions}

            valid_resume = (
                existing.get("schema_version") == SCHEMA_VERSION
                and existing.get("noise_seed") == seed
                and existing.get("noise_sha256") == noise_hash
                and existing.get("state_id") == state_id
                and existing.get("observation_fingerprints")
                    == observation["fingerprints"]
                and len(existing_records) == 13
                and set(existing_actions) == expected_ids
                and all(
                    r["token_sha256"]
                    == expected_token_hashes[r["condition_id"]]
                    and r["noise_sha256"] == noise_hash
                    for r in existing_records
                )
                and np.array_equal(
                    existing_actions["factual_reasoning"],
                    existing_actions["factual_reasoning_repeat"],
                )
            )

            if not valid_resume:
                raise RuntimeError(
                    f"Previously saved group failed resume "
                    f"validation: {destination}"
                )

            print(
                f"\nState {state_id}: validated completed group; skipped."
            )

            skipped_groups += 1
            continue

        print("\n" + "-" * 76)
        print(f"State {state_id}: running 13 conditions")
        print("-" * 76)

        records = []
        actions = {}

        for condition in conditions:

            condition_id = condition["id"]

            batch = make_batch(
                observation,
                condition["text"],
            )

            token_tensor = (
                batch["observation.language.tokens"]
                .detach()
                .cpu()
                .contiguous()
                .numpy()
            )

            token_hash = sha256_array(token_tensor)

            active_tokens = int(
                batch[
                    "observation.language.attention_mask"
                ].sum().item()
            )

            if token_hash != expected_token_hashes[condition_id]:
                raise RuntimeError(
                    f"Token fingerprint mismatch: "
                    f"state={state_id}, condition={condition_id}"
                )

            if active_tokens > 48:
                raise RuntimeError("Language truncation risk.")

            predicted, normalized, elapsed = infer(
                batch,
                noise,
            )

            actions[condition_id] = predicted

            records.append(
                {
                    "state_id": state_id,
                    "condition_id": condition_id,
                    "kind": condition["kind"],
                    "field": condition["field"],
                    "model_text_sha256": hashlib.sha256(
                        condition["text"].encode("utf-8")
                    ).hexdigest(),
                    "active_tokens": active_tokens,
                    "token_sha256": token_hash,
                    "noise_seed": seed,
                    "noise_sha256": noise_hash,
                    "normalized_action": normalized.tolist(),
                    "action": predicted.tolist(),
                    "inference_seconds": elapsed,
                }
            )

            print(
                f"{condition_id}: "
                f"action={predicted.tolist()} "
                f"time={elapsed:.3f}s"
            )

        factual = actions["factual_reasoning"]

        repeat = actions["factual_reasoning_repeat"]

        repeat_exact = bool(np.array_equal(factual, repeat))

        repeat_l2 = action_metrics(
            factual,
            repeat,
        )["action_l2"]

        print("\nFactual repeat exact:", repeat_exact)
        print("Factual repeat action L2:", repeat_l2)

        if not repeat_exact:
            raise RuntimeError(
                f"Factual repeat failed: seed={seed}, state={state_id}"
            )

        comparisons = []

        for record in records:

            if record["condition_id"] in {
                "factual_reasoning",
                "factual_reasoning_repeat",
            }:
                continue

            comparisons.append(
                {
                    "condition_id": record["condition_id"],
                    "kind": record["kind"],
                    "field": record["field"],
                    **action_metrics(
                        factual,
                        record["action"],
                    ),
                }
            )

        result = {
            "schema_version": SCHEMA_VERSION,
            "calendar_date": "2026-09-27",
            "experiment": (
                "multiseed_reasoning_conditioned_prompt_sensitivity"
            ),
            "checkpoint": str(CHECKPOINT),
            "state_id": state_id,
            "observation_path": observation["path"],
            "observation_fingerprints": observation["fingerprints"],
            "noise_seed": seed,
            "noise_shape": list(noise_shape),
            "noise_sha256": noise_hash,
            "noise_file": str(noise_path),
            "condition_count": len(records),
            "records": records,
            "comparisons_to_factual": comparisons,
            "factual_action": factual.tolist(),
            "factual_repeat_action": repeat.tolist(),
            "factual_repeat_exact": repeat_exact,
            "factual_repeat_action_l2": repeat_l2,
            "simulator_actions": 0,
            "interpretation_scope": (
                "Paired reasoning-conditioned prompt sensitivity "
                "under identical archived observation and explicit "
                "flow-matching noise. No independent learned "
                "reasoning adapter is involved."
            ),
        }

        save_json_atomic(destination, result)

        print("\nSaved:", destination)

        new_groups += 1


print("\n" + "=" * 76)
print("RUN SUMMARY")
print("=" * 76)

print("Newly completed groups:", new_groups)
print("Validated previously completed groups:", skipped_groups)
print("New model inferences:", new_groups * 13)

print("\nMULTI-SEED RUN: COMPLETED REQUESTED GROUPS")
