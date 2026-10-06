from pathlib import Path
import json, subprocess
from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[2]
OUT = Path("outputs/day18/05_demo_acquisition_plan.json")

HF_REPO = "yifengzhu-hf/LIBERO-datasets"
TARGET = "libero_spatial"

def req(x,m):
    if not x:
        raise RuntimeError(m)

def git(*a):
    return subprocess.check_output(["git",*a]).decode().strip()

print("="*72)
print("DAY 18 BLOCK 2 — DEMONSTRATION ACQUISITION METADATA AUDIT")
print("="*72)

req(git("rev-parse","--short","HEAD")=="4589164","bad HEAD")
req(git("rev-parse","--short","origin/main")=="4589164","bad origin")
req(git("status","--porcelain=v1","--untracked-files=all") in (
    "",
    "?? experiments/day18/05_plan_demo_acquisition.py\n"
    "?? outputs/day18/05_demo_acquisition_plan.txt"
), "unexpected repository changes")

api = HfApi()

info = api.dataset_info(
    repo_id=HF_REPO,
    files_metadata=True,
)

matches = []

for item in info.siblings:
    name = item.rfilename

    if TARGET.lower() in name.lower():
        size = getattr(item, "size", None)

        matches.append({
            "path": name,
            "size_bytes": size,
        })

req(len(matches) > 0,
    "No libero_spatial files found in official HF repository")

known_sizes = [
    x["size_bytes"]
    for x in matches
    if isinstance(x["size_bytes"], int)
]

total = sum(known_sizes)

plan = {
    "schema_version":
        "day18_block2_demo_acquisition_plan_v1",

    "scheduled_research_date": "2026-10-03",
    "actual_catchup_execution_date": "2026-10-07",
    "starting_commit": "4589164",

    "remote_source": {
        "provider": "Hugging Face",
        "repo_id": HF_REPO,
        "repo_revision": info.sha,
    },

    "target_suite": TARGET,

    "matching_remote_files": matches,
    "matching_file_count": len(matches),
    "known_total_size_bytes": total,
    "all_matching_sizes_known":
        len(known_sizes) == len(matches),

    "local_destination":
        str(
            Path.home()
            / "msc_thesis/data/libero/datasets"
            / TARGET
        ),

    "activity": {
        "metadata_network_requests": 1,
        "dataset_files_downloaded": 0,
        "packages_installed": 0,
        "model_inferences": 0,
        "training_steps": 0,
        "simulator_actions": 0,
    },

    "scientific_status": {
        "remote_dataset_metadata_verified": True,
        "expert_demonstration_files_locally_verified": False,
        "episode_structure_verified": False,
        "action_semantics_verified": False,
        "real_reasoning_annotations_accepted": 0,
        "real_episode_safe_splits_verified": False,
    },

    "training_readiness_gates": {
        "G1_field_semantics": "unverified",
        "G2_ground_truth_annotations": "unverified",
        "G3_leakage_safe_splits": "unverified",
        "G4_native_training_loss": "unverified",
        "G5_parameter_isolation": "unverified",
        "G6_controls_and_metrics": "unverified",
        "G7_compute_and_safety": "unverified",
    },
}

OUT.parent.mkdir(parents=True,exist_ok=True)
OUT.write_text(
    json.dumps(plan,indent=2,sort_keys=True)+"\n"
)

print("HF repository:", HF_REPO)
print("Repository revision:", info.sha)
print("Target suite:", TARGET)
print("Matching remote files:", len(matches))
print("Files with known sizes:", len(known_sizes))
print("Known total bytes:", total)
print("Known total GiB:", round(total/(1024**3),3))

print()
for item in matches:
    print(
        item["path"],
        item["size_bytes"]
    )

print()
print("PASS: official remote metadata queried")
print("PASS: libero_spatial remote files identified")
print("PASS: zero dataset files downloaded")
print("PASS: zero package installs")
print("PASS: zero inference/training/simulation")
print("PASS: G1-G7 remain unverified")
print("DAY 18 BLOCK 2 ACQUISITION PLAN: PASS")
