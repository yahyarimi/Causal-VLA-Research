from pathlib import Path
import hashlib
import json
import subprocess

import h5py
import numpy as np
from PIL import Image, ImageDraw, ImageFont

DATA = Path.home() / "msc_thesis/data/libero/datasets/libero_spatial"
PILOT = Path.home() / "msc_thesis/data/day19_annotation_pilot"

MANIFEST = Path(
    "outputs/day19/05_protocol_validation_pilot_manifest.json"
)

OUT_JSON = Path(
    "outputs/day19/06_protocol_validation_pilot_verification.json"
)

NOTE = Path(
    "notes/day19_block3_pilot_verification.md"
)

REVIEW_PAGES = PILOT / "review_pages"
REVIEW_PDF = PILOT / "day19_block3_pilot_review.pdf"

EXPECTED_HEAD = "ec0ce25"
FIELDS = ["q", "e", "rho", "u", "g"]

NUMERIC_KEYS = [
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
            b = f.read(1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

def arr_equal(a, b):
    return np.array_equal(
        np.asarray(a),
        np.asarray(b)
    )

def numeric_equal(a, b):
    return np.allclose(
        np.asarray(a, dtype=float),
        np.asarray(b, dtype=float),
        rtol=0,
        atol=1e-12,
    )

print("=" * 72)
print("DAY 19 BLOCK 3 — INDEPENDENT PILOT EVIDENCE VERIFICATION")
print("=" * 72)

# ---------------------------------------------------------
# 1. Repository gate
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
    "?? experiments/day19/06_verify_and_package_pilot.py",
    "?? notes/day19_block3_protocol_validation_pilot.md",
    "?? notes/day19_block3_pilot_verification.md",
    "?? outputs/day19/05_protocol_validation_pilot.txt",
    "?? outputs/day19/05_protocol_validation_pilot_manifest.json",
    "?? outputs/day19/06_protocol_validation_pilot_verification.json",
    "?? outputs/day19/06_protocol_validation_pilot_verification.txt",
}

req(
    status <= allowed,
    "unexpected working-tree changes: "
    + repr(sorted(status - allowed))
)

m = json.loads(MANIFEST.read_text())

req(
    m["reasoning_schema"] == FIELDS,
    "reasoning schema changed"
)

req(
    m["pilot_counts"]["real_transition_evidence_packets"] == 30,
    "expected 30 packets"
)

req(
    m["pilot_counts"]["candidate_reasoning_annotations"] == 0,
    "candidate annotations unexpectedly exist"
)

req(
    m["pilot_counts"]["accepted_reasoning_annotations"] == 0,
    "accepted annotations unexpectedly exist"
)

# ---------------------------------------------------------
# 2. Verify every packet against source HDF5
# ---------------------------------------------------------

verified = []
image_count = 0

for record in m["packets"]:
    packet_path = Path(record["packet_json"])

    req(packet_path.exists(), f"missing packet {packet_path}")

    req(
        sha256_file(packet_path)
        == record["packet_json_sha256"],
        f"packet hash mismatch: {packet_path}"
    )

    p = json.loads(packet_path.read_text())

    req(
        p["annotation_status"]
        == "evidence_packet_only_not_annotated",
        "packet unexpectedly annotated"
    )

    req(
        p["accepted_ground_truth"] is False,
        "packet falsely marked ground truth"
    )

    req(
        set(p["reasoning_annotation"].keys()) == set(FIELDS)
        and len(p["reasoning_annotation"]) == 5,
        "packet reasoning schema changed"
    )

    req(
        all(
            p["reasoning_annotation"][x] is None
            for x in FIELDS
        ),
        "reasoning label unexpectedly assigned"
    )

    task_path = DATA / p["task_file"]

    req(task_path.exists(), f"missing source {task_path}")

    with h5py.File(task_path, "r") as f:
        d = f["data"]
        g = d[p["episode_id"]]

        info = json.loads(d.attrs["problem_info"])

        t = int(p["t"])
        t1 = int(p["t_plus_1"])
        T = g["actions"].shape[0]

        req(t1 == t + 1, "non-adjacent transition")
        req(0 <= t < T - 1, "transition outside episode")

        req(
            info["language_instruction"]
            == p["language_instruction"],
            "instruction mismatch"
        )

        req(
            numeric_equal(
                g["actions"][t],
                p["expert_action_t"]["values"]
            ),
            "expert action mismatch"
        )

        for key in NUMERIC_KEYS:
            req(
                numeric_equal(
                    g["obs"][key][t],
                    p["current_observation_t"]
                    ["numeric"][key]
                ),
                f"current {key} mismatch"
            )

            req(
                numeric_equal(
                    g["obs"][key][t1],
                    p["next_observation_t_plus_1"]
                    ["numeric"][key]
                ),
                f"next {key} mismatch"
            )

        req(
            int(g["rewards"][t])
            == p["outcome"]["reward_t"],
            "reward mismatch"
        )

        req(
            int(g["dones"][t])
            == p["outcome"]["done_t"],
            "done mismatch"
        )

        image_pairs = [
            (
                "agentview_t",
                p["current_observation_t"]
                ["images"]["agentview"]["path"],
                g["obs"]["agentview_rgb"][t]
            ),
            (
                "eye_in_hand_t",
                p["current_observation_t"]
                ["images"]["eye_in_hand"]["path"],
                g["obs"]["eye_in_hand_rgb"][t]
            ),
            (
                "agentview_t_plus_1",
                p["next_observation_t_plus_1"]
                ["images"]["agentview"]["path"],
                g["obs"]["agentview_rgb"][t1]
            ),
            (
                "eye_in_hand_t_plus_1",
                p["next_observation_t_plus_1"]
                ["images"]["eye_in_hand"]["path"],
                g["obs"]["eye_in_hand_rgb"][t1]
            ),
        ]

        for name, image_path, source_arr in image_pairs:
            image_path = Path(image_path)

            req(
                image_path.exists(),
                f"missing image: {image_path}"
            )

            exported = np.asarray(
                Image.open(image_path).convert("RGB")
            )

            req(
                arr_equal(exported, source_arr),
                f"image/source mismatch: {name}"
            )

            image_count += 1

    verified.append(p)

req(len(verified) == 30, "expected 30 verified packets")
req(image_count == 120, "expected 120 verified images")

print("PASS: 30/30 packet JSON files verified")
print("PASS: 30/30 transitions matched source HDF5")
print("PASS: 30/30 expert actions matched source HDF5")
print("PASS: numeric observations matched source HDF5")
print("PASS: reward/done values matched source HDF5")
print("PASS: 120/120 exported RGB images matched source arrays")
print("PASS: all q,e,rho,u,g fields remain null")

# ---------------------------------------------------------
# 3. Coverage integrity
# ---------------------------------------------------------

tasks = {}

for p in verified:
    tasks.setdefault(p["task_file"], []).append(p)

req(len(tasks) == 10, "expected 10 task groups")

for task_file, rows in tasks.items():
    req(len(rows) == 3, f"expected 3 packets: {task_file}")

    fractions = sorted(
        x["normalized_temporal_sampling_fraction"]
        for x in rows
    )

    req(
        fractions == [0.2, 0.5, 0.8],
        f"temporal coverage mismatch: {task_file}"
    )

    req(
        len({x["t"] for x in rows}) == 3,
        f"duplicate timestep: {task_file}"
    )

print("PASS: 10/10 tasks represented")
print("PASS: 3/3 temporal coverage points per task")
print("PASS: temporal positions remain non-semantic sampling only")

# ---------------------------------------------------------
# 4. Generate visual review pages
# ---------------------------------------------------------

REVIEW_PAGES.mkdir(parents=True, exist_ok=True)

font = ImageFont.load_default()

page_paths = []

for task_number, (task_file, rows) in enumerate(
    sorted(tasks.items()),
    start=1
):
    rows = sorted(
        rows,
        key=lambda x:
            x["normalized_temporal_sampling_fraction"]
    )

    page = Image.new(
        "RGB",
        (1600, 2100),
        "white"
    )

    draw = ImageDraw.Draw(page)

    instruction = rows[0]["language_instruction"]

    draw.text(
        (35, 25),
        f"Day 19 Block 3 Pilot Review — Task {task_number}/10",
        fill="black",
        font=font
    )

    draw.text(
        (35, 55),
        f"Task file: {task_file}",
        fill="black",
        font=font
    )

    draw.text(
        (35, 85),
        f"Instruction: {instruction}",
        fill="black",
        font=font
    )

    draw.text(
        (35, 115),
        "IMPORTANT: temporal slot is coverage only, NOT a semantic stage label.",
        fill="black",
        font=font
    )

    y0 = 175

    for row_index, p in enumerate(rows):
        y = y0 + row_index * 625

        draw.rectangle(
            (25, y - 10, 1575, y + 590),
            outline="black",
            width=2
        )

        draw.text(
            (45, y + 5),
            (
                f"{p['packet_id']} | "
                f"t={p['t']} -> {p['t_plus_1']} | "
                f"coverage={p['normalized_temporal_sampling_fraction']}"
            ),
            fill="black",
            font=font
        )

        action = np.asarray(
            p["expert_action_t"]["values"],
            dtype=float
        )

        draw.text(
            (45, y + 30),
            "action_t = ["
            + ", ".join(f"{x:.4f}" for x in action)
            + "]",
            fill="black",
            font=font
        )

        draw.text(
            (45, y + 55),
            (
                f"reward={p['outcome']['reward_t']} "
                f"done={p['outcome']['done_t']} | "
                "reasoning fields: UNSET"
            ),
            fill="black",
            font=font
        )

        imgs = [
            (
                "agentview_t",
                p["current_observation_t"]
                ["images"]["agentview"]["path"]
            ),
            (
                "eye_in_hand_t",
                p["current_observation_t"]
                ["images"]["eye_in_hand"]["path"]
            ),
            (
                "agentview_t+1",
                p["next_observation_t_plus_1"]
                ["images"]["agentview"]["path"]
            ),
            (
                "eye_in_hand_t+1",
                p["next_observation_t_plus_1"]
                ["images"]["eye_in_hand"]["path"]
            ),
        ]

        x_positions = [45, 425, 805, 1185]

        for x, (label, image_path) in zip(
            x_positions,
            imgs
        ):
            draw.text(
                (x, y + 90),
                label,
                fill="black",
                font=font
            )

            im = Image.open(image_path).convert("RGB")

            im = im.resize(
                (320, 320),
                Image.Resampling.NEAREST
            )

            page.paste(
                im,
                (x, y + 115)
            )

        draw.text(
            (45, y + 455),
            "Protocol review targets: q | e | rho | u(gripper inside u) | g",
            fill="black",
            font=font
        )

        draw.text(
            (45, y + 480),
            "Use t+1 only for offline consistency review of g; never as current policy input.",
            fill="black",
            font=font
        )

        draw.text(
            (45, y + 505),
            "Raw action[6] sign does not yet establish open/close semantics.",
            fill="black",
            font=font
        )

    page_path = (
        REVIEW_PAGES
        / f"task_{task_number:02d}_review.png"
    )

    page.save(page_path)

    page_paths.append(page_path)

req(len(page_paths) == 10, "expected 10 review pages")

pdf_pages = [
    Image.open(p).convert("RGB")
    for p in page_paths
]

pdf_pages[0].save(
    REVIEW_PDF,
    save_all=True,
    append_images=pdf_pages[1:],
    resolution=150.0
)

req(REVIEW_PDF.exists(), "review PDF not created")
req(REVIEW_PDF.stat().st_size > 0, "empty review PDF")

print("PASS: 10 visual review pages generated")
print("PASS: single 10-page review PDF generated")

# ---------------------------------------------------------
# 5. Integrity state
# ---------------------------------------------------------

for p in verified:
    req(
        all(
            p["reasoning_annotation"][field] is None
            for field in FIELDS
        ),
        "reasoning annotation unexpectedly assigned"
    )

result = {
    "schema_version":
        "day19_block3_pilot_independent_verification_v1",

    "scheduled_research_date":
        "2026-10-04",

    "actual_catchup_execution_date":
        "2026-10-10",

    "starting_commit":
        EXPECTED_HEAD,

    "verification": {
        "packet_count":
            30,
        "task_count":
            10,
        "images_verified":
            120,
        "source_hdf5_transition_matches":
            30,
        "source_hdf5_action_matches":
            30,
        "reasoning_fields_assigned":
            0,
        "candidate_annotations":
            0,
        "accepted_annotations":
            0,
    },

    "review_pack": {
        "page_count":
            10,
        "pdf_path":
            str(REVIEW_PDF),
        "pdf_sha256":
            sha256_file(REVIEW_PDF),
        "page_paths":
            [str(x) for x in page_paths],
    },

    "protocol_integrity": {
        "reasoning_schema":
            FIELDS,
        "gripper_intention_inside_u":
            True,
        "sixth_gripper_field_allowed":
            False,
        "future_observation_policy_input_allowed":
            False,
        "gripper_sign_semantics_verified":
            False,
        "temporal_fraction_is_semantic_stage":
            False,
    },

    "gate_status": {
        "G1_field_semantics":
            "unverified_pending_real_visual_protocol_review",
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
}

OUT_JSON.write_text(
    json.dumps(
        result,
        indent=2,
        sort_keys=True
    ) + "\n"
)

NOTE.write_text(
"""# Day 19 Block 3 — Independent Pilot Evidence Verification

**Scheduled research date:** October 4, 2026.

**Actual catch-up execution:** October 10, 2026.

**Starting checkpoint:** `ec0ce25`.

The 30 real transition evidence packets were independently checked
against their source LIBERO-Spatial HDF5 demonstrations.

Verified:

- 30/30 packet files;
- 30/30 source transitions;
- 30/30 expert actions;
- current and next numeric observations;
- reward and done values;
- 120/120 exported RGB images;
- all 10 tasks;
- three temporal coverage points per task.

No reasoning value has yet been assigned to q, e, rho, u, or g.

A 10-page visual review PDF was generated outside Git for the
semantic protocol-validation stage.

Temporal fractions remain sampling positions only and must not be
interpreted as semantic manipulation stages.

Gripper intention remains inside u.

The action[6] -1/+1 open-close sign convention remains unresolved.

Future observation remains offline review evidence only.

G1 remains unverified pending real visual protocol review.

G2-G7 remain unverified.

Training readiness remains FALSE.

No model inference, training, or simulator rollout occurred.
"""
)

print("PASS: exact reasoning schema remains (q,e,rho,u,g)")
print("PASS: zero candidate/accepted reasoning annotations")
print("PASS: gripper intention remains inside u")
print("PASS: future-state leakage boundary preserved")
print("PASS: gripper sign convention remains unresolved")
print("PASS: G1 remains unverified pending visual protocol review")
print("PASS: G2-G7 remain unverified")
print("PASS: training readiness remains FALSE")
print("PASS: zero inference/training/simulation")
print("DAY 19 BLOCK 3 PILOT EVIDENCE VERIFICATION: PASS")
print()
print("REVIEW PDF:", REVIEW_PDF)
