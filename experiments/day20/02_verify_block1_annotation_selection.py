from pathlib import Path
import hashlib
import json
import subprocess

import h5py
import numpy as np

DATA = Path.home() / "msc_thesis/data/libero/datasets/libero_spatial"
SELECTION = Path("outputs/day20/01_real_annotation_selection.json")
DAY19_MANIFEST = Path(
    "outputs/day19/05_protocol_validation_pilot_manifest.json"
)
DAY19_CLOSURE = Path(
    "outputs/day19/09_day19_closure.json"
)

EXPECTED_HEAD = "56d04d3"

EXPECTED_IDS = [
    "task00_demo_0_slot1_t0019",
    "task01_demo_0_slot2_t0050",
    "task02_demo_0_slot3_t0120",
    "task03_demo_0_slot1_t0024",
    "task04_demo_0_slot2_t0056",
    "task05_demo_0_slot3_t0120",
    "task06_demo_0_slot1_t0019",
    "task07_demo_0_slot2_t0067",
    "task08_demo_0_slot3_t0122",
    "task09_demo_0_slot2_t0067",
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

def numeric_equal(a, b):
    return np.allclose(
        np.asarray(a, dtype=float),
        np.asarray(b, dtype=float),
        rtol=0,
        atol=1e-12,
    )

print("=" * 72)
print("DAY 20 BLOCK 1 — INDEPENDENT ANNOTATION-SELECTION VERIFICATION")
print("=" * 72)

req(
    git("rev-parse", "--short", "HEAD") == EXPECTED_HEAD,
    "unexpected HEAD"
)

req(
    git("rev-parse", "--short", "origin/main") == EXPECTED_HEAD,
    "unexpected origin/main"
)

selection = json.loads(SELECTION.read_text())
manifest = json.loads(DAY19_MANIFEST.read_text())
closure = json.loads(DAY19_CLOSURE.read_text())

# ---------------------------------------------------------
# 1. Confirm Day 19 readiness state
# ---------------------------------------------------------

req(
    closure["gate_status"]["G1_field_semantics"] == "verified",
    "G1 is not VERIFIED"
)

for gate in [
    "G2_ground_truth_annotations",
    "G3_leakage_safe_splits",
    "G4_native_training_loss",
    "G5_parameter_isolation",
    "G6_controls_and_metrics",
    "G7_compute_and_safety",
]:
    req(
        closure["gate_status"][gate] == "unverified",
        f"{gate} unexpectedly promoted"
    )

req(
    closure["day19_pilot"]["accepted_real_reasoning_annotations"] == 0,
    "accepted annotations already exist"
)

# ---------------------------------------------------------
# 2. Recover selected transition list robustly
# ---------------------------------------------------------

candidate_lists = []

def walk(obj, path="root"):
    if isinstance(obj, dict):
        for k, v in obj.items():
            walk(v, f"{path}.{k}")

    elif isinstance(obj, list):
        if (
            len(obj) == 10
            and all(isinstance(x, dict) for x in obj)
            and all("packet_id" in x for x in obj)
        ):
            candidate_lists.append((path, obj))

        for i, v in enumerate(obj):
            walk(v, f"{path}[{i}]")

walk(selection)

req(
    len(candidate_lists) >= 1,
    "could not locate 10-transition selected set"
)

matching = []

for path, rows in candidate_lists:
    ids = [x["packet_id"] for x in rows]

    if set(ids) == set(EXPECTED_IDS):
        matching.append((path, rows))

req(
    len(matching) == 1,
    f"expected exactly one matching selected set, found {len(matching)}"
)

selection_path, selected = matching[0]

selected_by_id = {
    x["packet_id"]: x
    for x in selected
}

req(
    len(selected_by_id) == 10,
    "duplicate selected packet IDs"
)

print("PASS: exactly 10 selected transitions recovered")
print("PASS: selected IDs match Block 1 console record")

# ---------------------------------------------------------
# 3. Match selections to verified Day 19 source pool
# ---------------------------------------------------------

pool = {
    x["packet_id"]: x
    for x in manifest["packets"]
}

req(len(pool) == 30, "expected 30 Day 19 pilot packets")

fractions = []
task_files = set()

for packet_id in EXPECTED_IDS:
    req(packet_id in pool, f"{packet_id} absent from Day 19 pool")

    source_record = pool[packet_id]

    fractions.append(
        float(source_record["temporal_fraction"])
    )

    task_files.add(
        source_record["task_file"]
    )

req(len(task_files) == 10, "selection does not cover 10 tasks")

req(
    fractions.count(0.2) == 3,
    "expected 3 early transitions"
)

req(
    fractions.count(0.5) == 4,
    "expected 4 middle transitions"
)

req(
    fractions.count(0.8) == 3,
    "expected 3 late transitions"
)

print("PASS: selected set spans 10/10 tasks")
print("PASS: temporal coverage = 3 early / 4 middle / 3 late")

# ---------------------------------------------------------
# 4. Verify packet hashes and source HDF5 transitions
# ---------------------------------------------------------

verified_packets = 0

for packet_id in EXPECTED_IDS:
    source_record = pool[packet_id]

    packet_path = Path(
        source_record["packet_json"]
    )

    req(
        packet_path.exists(),
        f"missing packet JSON: {packet_id}"
    )

    req(
        sha256_file(packet_path)
        == source_record["packet_json_sha256"],
        f"packet hash mismatch: {packet_id}"
    )

    packet = json.loads(
        packet_path.read_text()
    )

    req(
        packet["annotation_status"]
        == "evidence_packet_only_not_annotated",
        f"{packet_id} unexpectedly annotated"
    )

    req(
        packet["accepted_ground_truth"] is False,
        f"{packet_id} falsely marked ground truth"
    )

    reasoning = packet["reasoning_annotation"]

    req(
        set(reasoning.keys())
        == {"q", "e", "rho", "u", "g"},
        f"{packet_id} reasoning schema changed"
    )

    req(
        all(reasoning[k] is None for k in reasoning),
        f"{packet_id} already contains reasoning values"
    )

    h5_path = DATA / packet["task_file"]

    req(
        h5_path.exists(),
        f"source HDF5 missing: {packet['task_file']}"
    )

    with h5py.File(h5_path, "r") as f:
        d = f["data"]
        demo = d[packet["episode_id"]]

        t = int(packet["t"])
        t1 = int(packet["t_plus_1"])
        T = demo["actions"].shape[0]

        req(
            0 <= t < T - 1,
            f"invalid timestep: {packet_id}"
        )

        req(
            t1 == t + 1,
            f"non-adjacent transition: {packet_id}"
        )

        req(
            numeric_equal(
                demo["actions"][t],
                packet["expert_action_t"]["values"]
            ),
            f"action mismatch: {packet_id}"
        )

        for key in [
            "ee_pos",
            "ee_ori",
            "ee_states",
            "gripper_states",
            "joint_states",
        ]:
            req(
                numeric_equal(
                    demo["obs"][key][t],
                    packet[
                        "current_observation_t"
                    ]["numeric"][key]
                ),
                f"{packet_id}: current {key} mismatch"
            )

            req(
                numeric_equal(
                    demo["obs"][key][t1],
                    packet[
                        "next_observation_t_plus_1"
                    ]["numeric"][key]
                ),
                f"{packet_id}: next {key} mismatch"
            )

    verified_packets += 1

req(verified_packets == 10, "verification count mismatch")

print("PASS: 10/10 packet hashes verified")
print("PASS: 10/10 transitions independently matched HDF5")
print("PASS: 10/10 expert actions independently matched HDF5")
print("PASS: current/next numeric evidence independently matched")

# ---------------------------------------------------------
# 5. Scientific-integrity assertions
# ---------------------------------------------------------

text = json.dumps(selection).lower()

req(
    selection["annotation_counts"]["accepted_real_annotations"] == 0,
    "selection artifact does not preserve zero accepted annotations"
)

req(
    "training_ready" not in selection
    or selection["training_ready"] is False,
    "training unexpectedly ready"
)

print("PASS: exact reasoning schema remains (q,e,rho,u,g)")
print("PASS: zero accepted real reasoning annotations")
print("PASS: G1 remains VERIFIED")
print("PASS: G2-G7 remain UNVERIFIED")
print("PASS: training readiness remains FALSE")
print("DAY 20 BLOCK 1 INDEPENDENT VERIFICATION: PASS")
