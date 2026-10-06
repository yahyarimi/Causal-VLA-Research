from pathlib import Path
import copy, hashlib, json, subprocess

ROOT = Path(__file__).resolve().parents[2]

PREFLIGHT = "outputs/day18/01_libero_demo_source_preflight.json"
AUDIT = "outputs/day18/02_libero_demo_source_audit.json"
REPORT = "reports/datasets/day18_libero_demo_source_audit.md"

def req(x, m):
    if not x:
        raise RuntimeError(m)

def load(p):
    return json.loads(Path(p).read_text())

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def git(*a):
    return subprocess.check_output(["git", *a]).decode().strip()

print("=" * 72)
print("DAY 18 BLOCK 1 — INDEPENDENT SOURCE AUDIT VERIFICATION")
print("=" * 72)

req(git("rev-parse","--short","HEAD") == "c4f546d", "bad HEAD")
req(git("rev-parse","--short","origin/main") == "c4f546d", "bad origin")

pre = load(PREFLIGHT)
audit = load(AUDIT)

req(audit["schema_version"] ==
    "day18_block1_libero_demo_source_audit_v1", "bad schema")

req(audit["scheduled_research_date"] == "2026-10-03", "bad schedule")
req(audit["starting_commit"] == "c4f546d", "bad start")

req(audit["libero_repository"]["commit"] ==
    "8f1084e3132a39270c3a13ebe37270a43ece2a01",
    "LIBERO commit mismatch")

req(audit["libero_repository"]["origin"] ==
    "https://github.com/Lifelong-Robot-Learning/LIBERO.git",
    "LIBERO origin mismatch")

for k in ("readme","downloader","preflight"):
    p = audit["source_files"][k]["path"]
    req(Path(p).is_file(), f"missing {k}")
    req(sha(p) == audit["source_files"][k]["sha256"],
        f"hash mismatch {k}")

suites = audit["suite_presence"]
req(set(suites) == {
    "libero_spatial","libero_object","libero_goal","libero_100"
}, "suite inventory mismatch")

req(all(v["in_downloader"] for v in suites.values()),
    "suite missing from downloader")

ev = audit["local_source_evidence"]
req(ev["human_teleoperation_text_found"] is True,
    "teleoperation evidence missing")
req(ev["huggingface_text_found"] is True,
    "HF evidence missing")
req(ev["dataset_license_text_found"] is True,
    "license evidence missing")

# Important: HDF5 was NOT established by this source audit.
req(ev["hdf5_text_found"] is False,
    "HDF5 claim changed unexpectedly")

local = audit["local_dataset_state"]
req(local["file_count"] == 0, "dataset root no longer recorded empty")
req(local["demonstration_like_file_count"] == 0,
    "demo-like files unexpectedly claimed")

status = audit["scientific_status"]
req(status["authoritative_local_libero_checkout_verified"] is True,
    "checkout not verified")
req(status["dataset_download_mechanism_locally_identified"] is True,
    "downloader not identified")
req(status["expert_demonstration_files_locally_verified"] is False,
    "expert demos falsely verified")
req(status["expert_episode_structure_verified"] is False,
    "episode structure falsely verified")
req(status["expert_action_semantics_verified"] is False,
    "action semantics falsely verified")
req(status["real_reasoning_annotations_accepted"] == 0,
    "real labels falsely claimed")
req(status["real_episode_safe_splits_verified"] is False,
    "real splits falsely verified")

req(len(audit["training_readiness_gates"]) == 7, "bad gate count")
req(all(v == "unverified"
        for v in audit["training_readiness_gates"].values()),
    "gate promoted")

req(all(v == 0 for v in audit["activity_counts"].values()),
    "unexpected activity")

req(Path(REPORT).is_file(), "report missing")

# report is expected to be ignored by datasets/ rule
ignored = subprocess.run(
    ["git","check-ignore","-q","--",REPORT]
).returncode == 0
req(ignored, "dataset report ignore rule not found")

# In-memory corruption tests
tests = []

def add(name, fn):
    c = copy.deepcopy(audit)
    fn(c)
    tests.append((name,c))

add("fake expert demos",
    lambda x: x["scientific_status"].update(
        expert_demonstration_files_locally_verified=True))
add("fake episode structure",
    lambda x: x["scientific_status"].update(
        expert_episode_structure_verified=True))
add("fake action semantics",
    lambda x: x["scientific_status"].update(
        expert_action_semantics_verified=True))
add("fake real labels",
    lambda x: x["scientific_status"].update(
        real_reasoning_annotations_accepted=10))
add("fake safe splits",
    lambda x: x["scientific_status"].update(
        real_episode_safe_splits_verified=True))
add("fake HDF5 evidence",
    lambda x: x["local_source_evidence"].update(
        hdf5_text_found=True))
add("fake dataset files",
    lambda x: x["local_dataset_state"].update(file_count=1))
add("fake downloads",
    lambda x: x["activity_counts"].update(downloads=1))
add("fake installs",
    lambda x: x["activity_counts"].update(package_installs=1))
add("fake inference",
    lambda x: x["activity_counts"].update(model_inferences=1))
add("fake training",
    lambda x: x["activity_counts"].update(adapter_training_steps=1))
add("fake simulation",
    lambda x: x["activity_counts"].update(simulator_actions=1))
add("promote G1",
    lambda x: x["training_readiness_gates"].update(
        G1_field_semantics="verified"))

def validate(x):
    req(x["scientific_status"]["expert_demonstration_files_locally_verified"] is False, "expert")
    req(x["scientific_status"]["expert_episode_structure_verified"] is False, "episode")
    req(x["scientific_status"]["expert_action_semantics_verified"] is False, "action")
    req(x["scientific_status"]["real_reasoning_annotations_accepted"] == 0, "labels")
    req(x["scientific_status"]["real_episode_safe_splits_verified"] is False, "split")
    req(x["local_source_evidence"]["hdf5_text_found"] is False, "hdf5")
    req(x["local_dataset_state"]["file_count"] == 0, "files")
    req(all(v == 0 for v in x["activity_counts"].values()), "activity")
    req(all(v == "unverified"
            for v in x["training_readiness_gates"].values()), "gates")

for name, case in tests:
    try:
        validate(case)
    except RuntimeError:
        print("PASS rejected:", name)
    else:
        raise RuntimeError("CORRUPTION ACCEPTED: " + name)

validate(audit)

print()
print("LIBERO source commit: PASS")
print("Four downloader suites: 4/4 PASS")
print("Historical source hashes: 3/3 PASS")
print("Negative tests: 13/13 PASS")
print("Expert demo files verified: 0")
print("HDF5 format established: NO")
print("Training-readiness gates: 7/7 UNVERIFIED")
print("Downloads/installs/inference/training/simulation: 0")
print("DAY 18 BLOCK 1 INDEPENDENT VERIFICATION: PASS")
