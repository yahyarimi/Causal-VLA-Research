"""Day 38 Block 3G — inspect reconstruction assets without reading state values."""

from pathlib import Path
from datetime import datetime
import ast
import hashlib
import json
import subprocess
import h5py

ROOT = Path(__file__).resolve().parents[2]
BASE = "31f7b7d"
SCRIPT = "experiments/day38/03g_audit_reconstruction_assets.py"
OUTPUT = "outputs/day38/03g_reconstruction_assets_audit.json"

STEPS = [
    "03_audit_rollout_prerequisites",
    "03b_trace_observation_mapping",
    "03c_trace_observation_construction",
    "03d_locate_observation_bundle_producer",
    "03e_verify_observation_construction",
    "03f_audit_bddl_provenance",
]

def req(ok, message):
    if not ok:
        raise RuntimeError(message)

def git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=ROOT, text=True
    ).strip()

def status():
    return set(git(
        "status", "--porcelain", "--untracked-files=all"
    ).splitlines())

def heading(text):
    print("\n" + "=" * 66)
    print(text)
    print("=" * 66)

heading("DAY 38 BLOCK 3G — RECONSTRUCTION ASSET AUDIT")

expected = {
    "?? " + f"experiments/day38/{name}.py"
    for name in STEPS
} | {
    "?? " + f"outputs/day38/{name}.json"
    for name in (
        "03_rollout_prerequisites_audit",
        "03b_observation_mapping_trace",
        "03c_observation_construction_trace",
        "03d_observation_bundle_producer",
        "03e_observation_construction_verification",
        "03f_bddl_provenance_audit",
    )
} | {"?? " + SCRIPT}

req(git("rev-parse", "--short", "HEAD") == BASE,
    "Unexpected baseline")
req(git("branch", "--show-current") == "main",
    "Unexpected branch")
req(git("rev-parse", "HEAD") == git("rev-parse", "origin/main"),
    "GitHub not synchronized")
req(status() == expected,
    "Unexpected working tree: " + repr(sorted(status())))
req(not (ROOT / OUTPUT).exists(), "Evidence already exists")

ast.parse((ROOT / SCRIPT).read_text(encoding="utf-8"))

previous = json.loads(
    (ROOT / "outputs/day38/03f_bddl_provenance_audit.json")
    .read_text(encoding="utf-8")
)

req(previous["status"] == "BDDL_PROVENANCE_STATIC_AUDIT_COMPLETED",
    "Prior BDDL audit incomplete")
req(previous["baseline_commit"] == BASE,
    "Prior BDDL audit baseline mismatch")
req(previous["optimizer_steps"] == 0, "Optimizer activity detected")
req(previous["adapter_conditioning_authorized"] is False,
    "Adapter authorization changed")
req(all(previous["gates"][g] == "UNVERIFIED"
        for g in ("G5", "G6", "G7")),
    "Scientific gates unexpectedly changed")

print("PASS: Git baseline and previous BDDL audit verified")
print("PASS: scientific restrictions preserved")

heading("1. INSPECT HDF5 EPISODE ATTRIBUTE DESCRIPTORS")

hdf5 = Path(previous["original_hdf5_path"])
req(hdf5.is_file(), "Original demonstration unavailable")

attributes = {}
with h5py.File(hdf5, "r") as f:
    episode = f["data/demo_0"]
    for name in ("init_state", "model_file", "num_samples"):
        req(name in episode.attrs, f"Missing attribute {name}")
        attr_id = episode.attrs.get_id(name)
        attributes[name] = {
            "shape": list(attr_id.shape),
            "dtype": str(attr_id.dtype),
            "storage_size_bytes": int(attr_id.get_storage_size()),
            "content_read": False,
        }
        print(name + ":")
        print("  shape:", attributes[name]["shape"])
        print("  dtype:", attributes[name]["dtype"])
        print("  stored bytes:", attributes[name]["storage_size_bytes"])

    req(list(episode["actions"].shape) == [98, 7],
        "Recorded action schema changed")

print("PASS: attribute descriptors inspected")
print("PASS: no attribute contents or expert actions read")

heading("2. EXAMINE AVAILABLE BDDL STRUCTURE")

path = Path(
    previous["available_bddl_definition"]["path"]
)
req(path.is_file(), "Recorded BDDL file unavailable")

digest = hashlib.sha256(path.read_bytes()).hexdigest()
req(digest == previous["available_bddl_definition"]["sha256"],
    "BDDL content fingerprint changed")

lines = path.read_text(
    encoding="utf-8", errors="replace"
).splitlines()

sections = {}
for label in (
    ":language", ":objects", ":init", ":goal",
    ":regions", ":fixtures", ":movable_objects",
):
    indices = [
        i for i, line in enumerate(lines)
        if "(" + label in line.lower()
    ]
    sections[label] = [i + 1 for i in indices]

    print(label, "starts at lines:", sections[label])

print("\nTask header:")
for line in lines[:5]:
    print(" ", line.strip()[:200])

print("\nObject and goal sections:")
for section_name in (":objects", ":init", ":goal"):
    for line_number in sections[section_name][:1]:
        lo = line_number - 1
        for i in range(lo, min(len(lines), lo + 18)):
            print(f" {i + 1}: {lines[i][:180]}")

print("PASS: available BDDL sections inspected")
print("NOTE: missing alternate definition remains unverified")

heading("3. ASSESS WHAT CAN BE CLAIMED")

alternate = previous["exact_alternate_file_matches"]
req(not alternate, "Alternate availability has changed")

print("Original episode initialization descriptor: AVAILABLE")
print("Original episode model-file descriptor: AVAILABLE")
print("Initialization and XML contents: NOT READ")
print("Local HDF5-referenced BDDL: AVAILABLE")
print("Exact alternate BDDL: NOT FOUND")
print("Task equivalence: UNVERIFIED")
print("Runtime reconstruction: UNVERIFIED")
print("Model-to-controller calibration: UNVERIFIED")
print("LIBERO rollout: NOT PERFORMED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")

heading("4. SAVE STRUCTURED EVIDENCE")

record = {
    "research_day": 38,
    "block": 3,
    "substep": "reconstruction_attribute_and_bddl_structure",
    "baseline_commit": BASE,
    "recorded_at": datetime.now().astimezone().isoformat(),
    "status": "RECONSTRUCTION_ASSET_DESCRIPTORS_AUDITED",
    "previous_bddl_evidence_verified": True,
    "original_hdf5_path": str(hdf5),
    "episode": "demo_0",
    "episode_attribute_descriptors": attributes,
    "available_bddl_file": str(path),
    "available_bddl_sha256": digest,
    "available_bddl_section_lines": sections,
    "exact_alternate_bddl_present": False,
    "initial_state_values_read": False,
    "model_xml_content_read": False,
    "observation_values_read": False,
    "expert_action_values_read": False,
    "bddl_task_equivalence_verified": False,
    "original_environment_reconstruction_verified": False,
    "runtime_controller_compatibility_verified": False,
    "model_to_controller_calibration_verified": False,
    "live_rollout_authorized": False,
    "action_adapter_authorized": False,
    "model_weights_loaded": False,
    "policy_inference_executed": False,
    "simulator_imported": False,
    "simulator_actions_executed": False,
    "libero_task_success_evaluated": False,
    "non_oracle_reasoning_generator_verified": False,
    "global_policy_input_enforcement_verified": False,
    "global_adapter_enforcement_verified": False,
    "adapter_conditioning_authorized": False,
    "optimizer_created": False,
    "optimizer_steps": 0,
    "training_performed": False,
    "training_readiness": False,
    "gates": {
        "G5": "UNVERIFIED",
        "G6": "UNVERIFIED",
        "G7": "UNVERIFIED",
    },
}

with (ROOT / OUTPUT).open("x", encoding="utf-8") as f:
    json.dump(record, f, indent=2)
    f.write("\n")

req(status() == expected | {"?? " + OUTPUT},
    "Unexpected repository changes after audit")

print("PASS: reconstruction asset descriptors saved")
print("PASS: original demonstration unchanged")
print("PASS: no expert actions or observation values read")
print("PASS: no simulator, model inference, optimizer or training")
print("PASS: adapter conditioning remains DENIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")
print("PASS: Git baseline unchanged")

heading("DAY 38 BLOCK 3G COMPLETE")
