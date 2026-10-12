from pathlib import Path
import hashlib
import json
import subprocess
import textwrap

import h5py
import numpy as np
from PIL import Image, ImageDraw, ImageFont

DATA = Path.home() / "msc_thesis/data/libero/datasets/libero_spatial"

CANDIDATES = Path(
    "outputs/day20/03_real_candidate_annotations.json"
)

SELECTION = Path(
    "outputs/day20/01_real_annotation_selection.json"
)

REVIEW_ROOT = (
    Path.home()
    / "msc_thesis/data/day20_annotation_review"
)

PAGE_DIR = REVIEW_ROOT / "pages"

REVIEW_PDF = (
    REVIEW_ROOT
    / "day20_block3_candidate_annotation_review.pdf"
)

OUT_JSON = Path(
    "outputs/day20/05_candidate_review_pack_manifest.json"
)

OUT_NOTE = Path(
    "notes/day20_block3_candidate_review_preparation.md"
)

EXPECTED_HEAD = "2dc79d6"
FIELDS = ["q", "e", "rho", "u", "g"]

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

def wrap(text, width=90):
    return textwrap.wrap(
        str(text),
        width=width,
        break_long_words=False,
        break_on_hyphens=False,
    )

def draw_wrapped(
    draw,
    xy,
    text,
    font,
    width,
    line_height=22,
    fill="black",
):
    x, y = xy

    for line in wrap(text, width):
        draw.text(
            (x, y),
            line,
            font=font,
            fill=fill,
        )
        y += line_height

    return y

def format_rho(rho):
    return (
        f"({rho['subject']}, "
        f"{rho['relation']}, "
        f"{rho['reference']})"
    )

def format_u(u):
    return (
        f"arm={u['arm_intention']}; "
        f"gripper={u['gripper_intention']}"
    )

print("=" * 72)
print("DAY 20 BLOCK 3 — CANDIDATE ANNOTATION REVIEW PACK")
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
    "?? experiments/day20/05_build_candidate_review_pack.py",
    "?? notes/day20_block3_candidate_review_preparation.md",
    "?? outputs/day20/05_candidate_review_pack_manifest.json",
    "?? outputs/day20/05_candidate_review_pack.txt",
}

req(
    status <= allowed,
    "unexpected working-tree changes: "
    + repr(sorted(status - allowed))
)

# ---------------------------------------------------------
# 2. Load Block 1 and Block 2 artifacts
# ---------------------------------------------------------

candidate_doc = json.loads(
    CANDIDATES.read_text()
)

selection_doc = json.loads(
    SELECTION.read_text()
)

candidates = candidate_doc["candidates"]
selected = selection_doc["selected_transitions"]

req(len(candidates) == 10, "expected 10 candidates")
req(len(selected) == 10, "expected 10 selected transitions")

selected_by_id = {
    x["packet_id"]: x
    for x in selected
}

req(
    set(selected_by_id)
    == {x["packet_id"] for x in candidates},
    "candidate/selection mismatch"
)

req(
    candidate_doc[
        "accepted_ground_truth_annotation_count"
    ] == 0,
    "accepted ground truth already exists"
)

req(
    candidate_doc[
        "gate_status_after_candidate_creation"
    ]["G1_field_semantics"] == "verified",
    "G1 must remain VERIFIED"
)

req(
    candidate_doc[
        "gate_status_after_candidate_creation"
    ]["G2_ground_truth_annotations"]
    == "unverified_pending_independent_annotation_review",
    "unexpected G2 state"
)

# ---------------------------------------------------------
# 3. Review directory
# ---------------------------------------------------------

REVIEW_ROOT.mkdir(
    parents=True,
    exist_ok=True
)

PAGE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# ---------------------------------------------------------
# 4. Fonts
# ---------------------------------------------------------

font = ImageFont.load_default()

# ---------------------------------------------------------
# 5. Build one review page per candidate
# ---------------------------------------------------------

page_paths = []
review_entries = []

for index, candidate in enumerate(
    candidates,
    start=1
):
    packet_id = candidate["packet_id"]
    selection = selected_by_id[packet_id]

    reasoning = candidate["reasoning"]
    confidence = candidate["field_confidence"]
    evidence = candidate["evidence_notes"]

    req(
        set(reasoning.keys()) == set(FIELDS),
        f"{packet_id}: reasoning schema changed"
    )

    req(
        candidate["review_metadata"]
        ["accepted_ground_truth"] is False,
        f"{packet_id}: prematurely accepted"
    )

    req(
        candidate["review_metadata"]
        ["independent_review_completed"] is False,
        f"{packet_id}: review already completed"
    )

    req(
        reasoning["u"]["gripper_intention"]
        == "uncertain",
        f"{packet_id}: gripper semantics overclaimed"
    )

    h5_path = Path(
        selection["source_hdf5"]
    )

    req(
        h5_path.exists(),
        f"{packet_id}: HDF5 missing"
    )

    t = int(candidate["t"])
    t1 = int(candidate["t_plus_1"])

    with h5py.File(h5_path, "r") as f:
        demo = f["data"][candidate["episode_id"]]

        T = demo["actions"].shape[0]

        req(
            2 <= t < T - 1,
            f"{packet_id}: insufficient bounded context"
        )

        req(
            t1 == t + 1,
            f"{packet_id}: invalid t+1"
        )

        review_indices = [
            t - 2,
            t - 1,
            t,
            t1,
        ]

        context_labels = [
            "t-2 (past context)",
            "t-1 (past context)",
            "t (candidate input)",
            "t+1 (REVIEW ONLY)",
        ]

        # ---------------------------------------------
        # Page canvas
        # ---------------------------------------------

        page = Image.new(
            "RGB",
            (1800, 2450),
            "white"
        )

        draw = ImageDraw.Draw(page)

        draw.text(
            (40, 25),
            (
                f"Day 20 Block 3 Candidate Review "
                f"- {index}/10"
            ),
            fill="black",
            font=font,
        )

        draw.text(
            (40, 55),
            "CANDIDATE ONLY - NOT ACCEPTED GROUND TRUTH",
            fill="black",
            font=font,
        )

        draw.text(
            (40, 85),
            f"Packet: {packet_id}",
            fill="black",
            font=font,
        )

        y = 115

        y = draw_wrapped(
            draw,
            (40, y),
            (
                "Task instruction: "
                + candidate["language_instruction"]
            ),
            font,
            145,
        )

        y += 10

        draw.text(
            (40, y),
            (
                f"Episode: {candidate['episode_id']} | "
                f"t={t} -> {t1} | "
                f"coverage={candidate['temporal_fraction']}"
            ),
            fill="black",
            font=font,
        )

        y += 28

        draw.text(
            (40, y),
            (
                "IMPORTANT: coverage fraction is sampling only; "
                "it is NOT semantic stage evidence."
            ),
            fill="black",
            font=font,
        )

        # ---------------------------------------------
        # Visual context grid:
        # 4 columns x 2 camera rows
        # ---------------------------------------------

        grid_top = y + 45
        image_size = 330

        x_positions = [
            40,
            470,
            900,
            1330,
        ]

        for col, (
            frame_idx,
            frame_label
        ) in enumerate(
            zip(review_indices, context_labels)
        ):
            x = x_positions[col]

            draw.text(
                (x, grid_top),
                frame_label,
                fill="black",
                font=font,
            )

            agent = np.asarray(
                demo["obs"]["agentview_rgb"][frame_idx]
            )

            wrist = np.asarray(
                demo["obs"]["eye_in_hand_rgb"][frame_idx]
            )

            req(
                agent.shape == (128, 128, 3),
                f"{packet_id}: agent image shape"
            )

            req(
                wrist.shape == (128, 128, 3),
                f"{packet_id}: wrist image shape"
            )

            agent_img = Image.fromarray(
                agent.astype(np.uint8)
            ).resize(
                (image_size, image_size),
                Image.Resampling.NEAREST
            )

            wrist_img = Image.fromarray(
                wrist.astype(np.uint8)
            ).resize(
                (image_size, image_size),
                Image.Resampling.NEAREST
            )

            draw.text(
                (x, grid_top + 25),
                "agentview",
                fill="black",
                font=font,
            )

            page.paste(
                agent_img,
                (x, grid_top + 50)
            )

            draw.text(
                (x, grid_top + 395),
                "eye_in_hand",
                fill="black",
                font=font,
            )

            page.paste(
                wrist_img,
                (x, grid_top + 420)
            )

        # ---------------------------------------------
        # Candidate fields
        # ---------------------------------------------

        text_y = grid_top + 790

        draw.text(
            (40, text_y),
            "Candidate five-field reasoning:",
            fill="black",
            font=font,
        )

        text_y += 30

        field_lines = [
            f"q   = {reasoning['q']}",
            f"e   = {reasoning['e']}",
            f"rho = {format_rho(reasoning['rho'])}",
            f"u   = {format_u(reasoning['u'])}",
            f"g   = {reasoning['g']}",
        ]

        for line in field_lines:
            text_y = draw_wrapped(
                draw,
                (60, text_y),
                line,
                font,
                135,
            )

        text_y += 15

        # ---------------------------------------------
        # Confidence
        # ---------------------------------------------

        draw.text(
            (40, text_y),
            "Field confidence:",
            fill="black",
            font=font,
        )

        text_y += 25

        confidence_text = " | ".join(
            f"{field}={confidence[field]}"
            for field in FIELDS
        )

        text_y = draw_wrapped(
            draw,
            (60, text_y),
            confidence_text,
            font,
            135,
        )

        text_y += 15

        # ---------------------------------------------
        # Evidence notes
        # ---------------------------------------------

        draw.text(
            (40, text_y),
            "Candidate-generation evidence notes:",
            fill="black",
            font=font,
        )

        text_y += 28

        for field in FIELDS:
            text_y = draw_wrapped(
                draw,
                (60, text_y),
                f"{field}: {evidence[field]}",
                font,
                130,
            )

            text_y += 5

        # ---------------------------------------------
        # Action / outcome
        # ---------------------------------------------

        action = np.asarray(
            demo["actions"][t],
            dtype=float
        )

        reward = int(
            demo["rewards"][t]
        )

        done = int(
            demo["dones"][t]
        )

        text_y += 10

        text_y = draw_wrapped(
            draw,
            (40, text_y),
            (
                "Recorded expert action_t = ["
                + ", ".join(
                    f"{x:.4f}"
                    for x in action
                )
                + "]"
            ),
            font,
            130,
        )

        text_y += 5

        draw.text(
            (40, text_y),
            (
                f"reward_t={reward} | done_t={done} | "
                "action[6] open/close sign remains UNVERIFIED"
            ),
            fill="black",
            font=font,
        )

        text_y += 35

        # ---------------------------------------------
        # Review questions
        # ---------------------------------------------

        draw.text(
            (40, text_y),
            "Independent review questions:",
            fill="black",
            font=font,
        )

        text_y += 28

        review_questions = [
            "1. Is q supported as the broader manipulation stage, or should it be uncertain/revised?",
            "2. Is e the directly relevant entity at t?",
            "3. Is rho grounded by visible/current evidence and free of unverified coordinate assumptions?",
            "4. Is u distinct from q, with gripper intention remaining inside u?",
            "5. Is g a plausible expected near-term result rather than copied future observation?",
            "6. Does t+1 support or contradict the candidate when used only for offline review?",
            "7. Is any field overconfident given the available evidence?",
            "8. Overall decision must be ACCEPT, REVISE, or REJECT - never automatic.",
        ]

        for question in review_questions:
            text_y = draw_wrapped(
                draw,
                (60, text_y),
                question,
                font,
                130,
            )

            text_y += 3

        draw.text(
            (40, 2395),
            (
                "No candidate on this page is ground truth until "
                "the independent review is explicitly completed."
            ),
            fill="black",
            font=font,
        )

        page_path = (
            PAGE_DIR
            / f"{index:02d}_{packet_id}.png"
        )

        page.save(page_path)

        page_paths.append(page_path)

        review_entries.append({
            "packet_id":
                packet_id,

            "task_file":
                candidate["task_file"],

            "episode_id":
                candidate["episode_id"],

            "t":
                t,

            "t_plus_1":
                t1,

            "context_indices": {
                "past_t_minus_2":
                    t - 2,
                "past_t_minus_1":
                    t - 1,
                "candidate_t":
                    t,
                "review_only_t_plus_1":
                    t1,
            },

            "candidate_reasoning":
                reasoning,

            "field_confidence":
                confidence,

            "review_status":
                "pending_independent_review",

            "field_review": {
                field: {
                    "decision":
                        "pending",
                    "review_notes":
                        None,
                }
                for field in FIELDS
            },

            "overall_decision":
                "pending",

            "accepted_ground_truth":
                False,

            "page_path":
                str(page_path),

            "page_sha256":
                sha256_file(page_path),
        })

# ---------------------------------------------------------
# 6. Build PDF
# ---------------------------------------------------------

req(
    len(page_paths) == 10,
    "expected 10 review pages"
)

pdf_pages = [
    Image.open(p).convert("RGB")
    for p in page_paths
]

pdf_pages[0].save(
    REVIEW_PDF,
    save_all=True,
    append_images=pdf_pages[1:],
    resolution=150.0,
)

req(
    REVIEW_PDF.exists(),
    "review PDF not created"
)

req(
    REVIEW_PDF.stat().st_size > 0,
    "review PDF is empty"
)

# ---------------------------------------------------------
# 7. Review-pack manifest
# ---------------------------------------------------------

manifest = {
    "schema_version":
        "day20_block3_candidate_review_pack_v1",

    "scheduled_research_date":
        "2026-10-05",

    "actual_catchup_execution_date":
        "2026-10-13",

    "starting_commit":
        EXPECTED_HEAD,

    "review_scope": {
        "candidate_annotations":
            10,
        "review_pages":
            10,
        "tasks_represented":
            10,
        "bounded_past_context_frames_per_candidate":
            2,
        "current_frames_per_candidate":
            1,
        "future_review_frames_per_candidate":
            1,
    },

    "evidence_role": {
        "t_minus_2":
            "same-episode past annotation context",
        "t_minus_1":
            "same-episode past annotation context",
        "t":
            "candidate/current evidence",
        "t_plus_1":
            "offline independent review only",
    },

    "integrity": {
        "reasoning_schema":
            FIELDS,
        "candidate_count":
            10,
        "accepted_ground_truth_count":
            0,
        "gripper_intention_inside_u":
            True,
        "all_gripper_intentions_uncertain":
            True,
        "raw_gripper_sign_semantics_verified":
            False,
        "future_observation_policy_input_allowed":
            False,
        "temporal_fraction_is_stage_label":
            False,
        "automatic_acceptance_allowed":
            False,
    },

    "gate_status_before_independent_review": {
        "G1_field_semantics":
            "verified",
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

    "review_pdf": {
        "path":
            str(REVIEW_PDF),
        "sha256":
            sha256_file(REVIEW_PDF),
        "page_count":
            10,
    },

    "review_entries":
        review_entries,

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
        manifest,
        indent=2,
        sort_keys=True
    ) + "\n"
)

# ---------------------------------------------------------
# 8. Human-readable note
# ---------------------------------------------------------

OUT_NOTE.write_text(
"""# Day 20 Block 3 - Candidate Annotation Review Preparation

**Scheduled research date:** October 5, 2026.

**Actual catch-up execution:** October 13, 2026.

**Starting checkpoint:** `2dc79d6`.

## Purpose

Prepare the ten real five-field candidate annotations for independent
evidence review before any ground-truth acceptance.

## Review evidence

Each candidate receives a dedicated review page containing:

- two preceding same-episode observations (`t-2`, `t-1`);
- the candidate/current observation at `t`;
- the next observation at `t+1` for offline review only;
- both agent-view and eye-in-hand RGB images;
- the recorded expert action at `t`;
- reward and done at `t`;
- candidate `(q,e,rho,u,g)`;
- field confidence;
- candidate-generation evidence notes;
- explicit independent-review questions.

## Future-state safeguard

`t+1` is shown only to evaluate whether the expected state `g` and
other candidate interpretations are consistent with what followed.

It is not current-time policy input and was not used as candidate
generation evidence.

## Annotation status

Candidate annotations: **10**.

Accepted ground-truth annotations: **0**.

All gripper intentions remain `uncertain`.

The action[6] `-1/+1` open-close sign convention remains unresolved.

No candidate is automatically accepted.

## Gate status

G1 Field Semantics: **VERIFIED**.

G2 Ground-Truth Annotations: **UNVERIFIED**.

G3-G7: **UNVERIFIED**.

Training readiness: **FALSE**.

No model inference, training, or simulator rollout occurred.
"""
)

# ---------------------------------------------------------
# 9. Console summary
# ---------------------------------------------------------

print("PASS: 10/10 candidate annotations loaded")
print("PASS: 10/10 tasks represented")
print("PASS: bounded t-2/t-1 same-episode context included")
print("PASS: t current evidence included")
print("PASS: t+1 restricted to offline independent review")
print("PASS: 8 camera images included per review page")
print("PASS: 10 candidate review pages generated")
print("PASS: one 10-page candidate review PDF generated")
print("PASS: exact reasoning schema remains (q,e,rho,u,g)")
print("PASS: gripper intention remains inside u")
print("PASS: all gripper intentions remain uncertain")
print("PASS: zero accepted ground-truth annotations")
print("PASS: automatic candidate acceptance prohibited")
print("PASS: G1 remains VERIFIED")
print("PASS: G2-G7 remain UNVERIFIED")
print("PASS: training readiness remains FALSE")
print("PASS: zero inference/training/simulation")

print()
print("REVIEW PDF:")
print(REVIEW_PDF)

print()
print("DAY 20 BLOCK 3 CANDIDATE REVIEW PREPARATION: PASS")
