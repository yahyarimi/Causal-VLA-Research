"""Day 39 Block 4M — historical source/task provenance audit.

Read-only:
  - committed research evidence
  - candidate BDDL text
  - fingerprint-pinned LIBERO Python files
  - local LIBERO Git metadata, when available

Historical equivalence cannot be inferred merely from matching
Git revisions, filenames, identifiers, or static geometry.

No original demonstration HDF5 access.
No LIBERO/MuJoCo/robosuite imports.
No policy inference, runtime adapter, training or optimizer.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
import ast
import json
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
BASELINE = "5931c44"

SCRIPT = "experiments/day39/04m_audit_historical_provenance.py"
OUTPUT = "outputs/day39/04m_historical_provenance.json"

PRIOR = {
    "4A": "outputs/day39/04a_bddl_task_provenance.json",
    "4B": "outputs/day39/04b_bddl_xml_structure.json",
    "4J": "outputs/day39/04j_reconstruction_dependencies.json",
    "4K": "outputs/day39/04k_dynamic_evaluation_trust.json",
    "4L": "outputs/day39/04l_yaw_registry_boundaries.json",
}

BDDL_SHA256 = (
    "9b59eb1287802868ad9bc78d58e6d36d4ba31134e679cfdbdf4b0feb660c959b"
)

XML_SHA256 = (
    "1442a29d61f2ab2ea6045406d44544ba5899223bb81902a3fa01a28e7edb8846"
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def run_command(args, cwd=ROOT):
    return subprocess.run(
        args,
        cwd=cwd,
        capture_output=True,
        check=False,
    )


def git(*args):
    result = run_command(["git", *args])
    require(
        result.returncode == 0,
        "Git command failed: " + " ".join(args),
    )
    return result.stdout.decode("utf-8").strip()


def git_probe(directory, *args):
    return run_command(
        ["git", "-C", str(directory), *args],
    )


def decode(result):
    return result.stdout.decode(
        "utf-8", errors="replace"
    ).strip()


def status():
    return set(
        git(
            "status", "--porcelain",
            "--untracked-files=all",
        ).splitlines()
    )


def sha(data):
    return sha256(data).hexdigest()


def section(title):
    print("\n" + "=" * 68, flush=True)
    print(title, flush=True)
    print("=" * 68, flush=True)


section("DAY 39 BLOCK 4M — HISTORICAL PROVENANCE PREFLIGHT")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected baseline commit",
)
require(
    git("branch", "--show-current") == "main",
    "Expected main branch",
)
require(
    git("rev-parse", "HEAD")
    == git("rev-parse", "origin/main"),
    "Local/remote mismatch",
)
require(
    status() == {"?? " + SCRIPT},
    "Unexpected working-tree scope: "
    + repr(sorted(status())),
)
require(
    not (ROOT / OUTPUT).exists(),
    "Refusing to overwrite Block 4M evidence",
)
require(
    Path(sys.prefix).name == "smolvla_local",
    "Expected smolvla_local environment",
)

ast.parse(
    (ROOT / SCRIPT).read_text(encoding="utf-8"),
    filename=SCRIPT,
)

records = {}

for block, relative in PRIOR.items():
    path = ROOT / relative

    require(
        path.is_file() and not path.is_symlink(),
        "Missing earlier evidence: " + block,
    )

    records[block] = json.loads(
        path.read_text(encoding="utf-8")
    )

a = records["4A"]
b = records["4B"]
j = records["4J"]
k = records["4K"]
l = records["4L"]

require(
    j["status"]
    == "STATIC_RECONSTRUCTION_DEPENDENCY_AUDIT_COMPLETED",
    "Block 4J evidence incomplete",
)
require(
    k["status"]
    == "STATIC_EVALUATION_TRUST_BOUNDARY_AUDIT_COMPLETED",
    "Block 4K evidence incomplete",
)
require(
    l["status"]
    == "STATIC_YAW_REGISTRY_BOUNDARY_AUDIT_COMPLETED",
    "Block 4L evidence incomplete",
)
require(
    l["baseline_commit"] == "d710f7d",
    "Block 4L baseline mismatch",
)
require(
    j["committed_block_count"] == 9,
    "Previous evidence manifest incomplete",
)

for block, record in records.items():
    require(
        record["optimizer_steps"] == 0
        and record["training_readiness"] is False
        and record["live_rollout_authorized"] is False
        and record["adapter_conditioning_authorized"] is False,
        "Scientific restriction changed in " + block,
    )
    require(
        all(
            record["gates"][gate] == "UNVERIFIED"
            for gate in ("G5", "G6", "G7")
        ),
        "Research gate promoted in " + block,
    )

print("PASS: baseline 5931c44 verified")
print("PASS: prior provenance evidence loaded")
print("PASS: scientific restrictions preserved")
print("PASS: exactly one untracked Block 4M script")


section("1. VERIFY CANDIDATE BDDL AND XML FINGERPRINT ANCHORS")

bddl_path = Path(b["bddl_path"]).resolve()

require(
    bddl_path.is_file()
    and not bddl_path.is_symlink(),
    "Candidate BDDL file missing",
)

bddl_raw = bddl_path.read_bytes()

require(
    len(bddl_raw) <= 200_000
    and sha(bddl_raw) == BDDL_SHA256,
    "Candidate BDDL fingerprint mismatch",
)

require(
    j["bddl_sha256"] == BDDL_SHA256
    and j["embedded_xml_sha256"] == XML_SHA256,
    "Previously recorded fingerprint anchors changed",
)

require(
    l["bddl_yaw_token_evidence"]["bddl_sha256"]
    == BDDL_SHA256,
    "Block 4L BDDL fingerprint mismatch",
)

bddl_text = bddl_raw.decode("utf-8")

sections = {
    "objects_marker": ":objects" in bddl_text,
    "regions_marker": ":regions" in bddl_text,
    "goal_marker": ":goal" in bddl_text,
    "yaw_marker": ":yaw_rotation" in bddl_text,
}

print("Candidate BDDL filename:", bddl_path.name)
print("BDDL SHA256:", sha(bddl_raw))
print("Recorded XML SHA256:", XML_SHA256)
print("Candidate BDDL section markers:", sections)

print("PASS: candidate BDDL fingerprint unchanged")
print("PASS: recorded XML fingerprint anchor preserved")
print("PASS: original demonstration HDF5 NOT opened")
print("LIMITATION: historical task identity still UNVERIFIED")


section("2. VERIFY LOCAL LIBERO SOURCE SNAPSHOT")

source_root = Path(j["source_root"]).resolve()
repo_candidate = source_root.parent.parent

require(
    source_root.is_dir()
    and source_root.name == "libero"
    and repo_candidate.is_dir(),
    "Local LIBERO source tree missing",
)

require(
    source_root
    == Path(l["source_root"]).resolve(),
    "Local source root differs from Block 4L",
)

source_hashes = j["source_sha256"]

require(
    isinstance(source_hashes, dict)
    and len(source_hashes) == 9,
    "Expected nine pinned LIBERO source files",
)

for relative, expected_hash in sorted(source_hashes.items()):
    relpath = Path(relative)

    require(
        not relpath.is_absolute()
        and ".." not in relpath.parts,
        "Unsafe source path",
    )

    path = source_root / relpath

    require(
        path.is_file()
        and not path.is_symlink()
        and path.resolve().is_relative_to(source_root),
        "Invalid source path: " + relative,
    )

    require(
        sha(path.read_bytes()) == expected_hash,
        "LIBERO source fingerprint mismatch: " + relative,
    )

    print("PASS:", relative)

print("PASS: nine local source fingerprints unchanged")


section("3. INSPECT LOCAL LIBERO GIT METADATA")

probe = git_probe(
    repo_candidate, "rev-parse", "--show-toplevel"
)

git_available = probe.returncode == 0

git_info = {
    "available": git_available,
    "repository_root": None,
    "separate_from_thesis_repository": False,
    "head_commit": None,
    "head_commit_date": None,
    "branch": None,
    "remote_names": [],
    "tracked_file_modification_count": None,
    "historical_episode_commit_match_verified": False,
}

repository_root = None

if git_available:
    repository_root = Path(decode(probe)).resolve()

    require(
        repo_candidate.is_relative_to(repository_root),
        "Resolved Git repository does not contain LIBERO",
    )

    git_info["repository_root"] = str(repository_root)
    git_info["separate_from_thesis_repository"] = (
        repository_root != ROOT.resolve()
    )

    head_result = git_probe(
        repository_root, "rev-parse", "--verify", "HEAD"
    )

    if head_result.returncode == 0:
        git_info["head_commit"] = decode(head_result)

        date_result = git_probe(
            repository_root,
            "show", "-s", "--format=%cI", "HEAD"
        )

        if date_result.returncode == 0:
            git_info["head_commit_date"] = decode(date_result)

    branch_result = git_probe(
        repository_root,
        "symbolic-ref", "--quiet", "--short", "HEAD"
    )

    if branch_result.returncode == 0:
        git_info["branch"] = decode(branch_result)

    remotes_result = git_probe(repository_root, "remote")

    if remotes_result.returncode == 0:
        git_info["remote_names"] = (
            decode(remotes_result).splitlines()
            if decode(remotes_result) else []
        )

    modifications = git_probe(
        repository_root,
        "status", "--porcelain", "--untracked-files=no"
    )

    if modifications.returncode == 0:
        git_info["tracked_file_modification_count"] = len(
            decode(modifications).splitlines()
            if decode(modifications) else []
        )

    print("Local Git metadata: AVAILABLE")
    print("Repository root:", repository_root)
    print(
        "Separate LIBERO repository:",
        git_info["separate_from_thesis_repository"],
    )
    print("Local HEAD:", git_info["head_commit"])
    print("Local HEAD date:", git_info["head_commit_date"])
    print("Local branch:", git_info["branch"])
    print("Remote names:", git_info["remote_names"])
    print(
        "Tracked-file modification count:",
        git_info["tracked_file_modification_count"],
    )
else:
    print("Local LIBERO Git metadata: NOT AVAILABLE")
    print("Source fingerprints remain independently pinned")

print("LIMITATION: local Git HEAD is not historical episode proof")


section("4. CHECK FILE-LEVEL GIT SNAPSHOT CORRESPONDENCE")

candidates = [
    ("candidate_bddl", bddl_path, BDDL_SHA256)
]

for relative, expected_hash in sorted(source_hashes.items()):
    candidates.append(
        (
            "libero_source",
            source_root / relative,
            expected_hash,
        )
    )

snapshot_results = []

for kind, path, expected_hash in candidates:
    result = {
        "kind": kind,
        "path": str(path),
        "working_tree_sha256": expected_hash,
        "git_tracked": False,
        "git_head_content_matches_worktree": None,
        "file_last_commit": None,
        "file_last_commit_date": None,
        "historical_episode_identity_verified": False,
    }

    if (
        git_available
        and git_info["separate_from_thesis_repository"]
        and path.is_relative_to(repository_root)
    ):
        relative = str(path.relative_to(repository_root))

        tracked = git_probe(
            repository_root,
            "ls-files", "--error-unmatch", "--", relative
        )

        if tracked.returncode == 0:
            result["git_tracked"] = True

            head_blob = git_probe(
                repository_root,
                "show",
                "HEAD:" + relative,
            )

            if head_blob.returncode == 0:
                result["git_head_content_matches_worktree"] = (
                    sha(head_blob.stdout) == expected_hash
                )

            log = git_probe(
                repository_root,
                "log", "-1",
                "--format=%h|%cI",
                "--", relative,
            )

            if log.returncode == 0 and decode(log):
                pieces = decode(log).split("|", 1)
                result["file_last_commit"] = pieces[0]

                if len(pieces) == 2:
                    result["file_last_commit_date"] = pieces[1]

    snapshot_results.append(result)

    display_path = path.name if kind == "candidate_bddl" else (
        str(path.relative_to(source_root))
    )

    print(
        kind,
        "|",
        display_path,
        "| tracked:",
        result["git_tracked"],
        "| matches local HEAD:",
        result["git_head_content_matches_worktree"],
    )

require(
    len(snapshot_results) == 10,
    "Expected candidate BDDL plus nine source records",
)

tracked_count = sum(
    item["git_tracked"] for item in snapshot_results
)

matching_head_count = sum(
    item["git_head_content_matches_worktree"] is True
    for item in snapshot_results
)

print("Git-tracked candidate files:", tracked_count, "/ 10")
print("Files matching local Git HEAD:", matching_head_count)
print("PASS: ten file-level provenance records generated")
print("LIMITATION: local snapshot parity is not episode parity")


section("5. HISTORICAL IDENTITY EVIDENCE ASSESSMENT")

nodes = {
    item["id"]: item
    for item in j["dependency_graph"]
}

require(
    len(nodes) == 21,
    "Expected 21 reconstruction dependencies",
)

require(
    nodes["historical_bddl_identity"]["status"] == "OPEN",
    "Historical BDDL identity unexpectedly closed",
)
require(
    nodes["historical_source_identity"]["status"] == "OPEN",
    "Historical source identity unexpectedly closed",
)
require(
    nodes["live_libero_rollout"]["status"]
    == "NOT_AUTHORIZED",
    "Rollout authorization unexpectedly changed",
)

historical_evidence = {
    "candidate_bddl_fingerprint": "STATIC_VERIFIED",
    "recorded_xml_metadata_fingerprint": "STATIC_VERIFIED",
    "candidate_bddl_region_correspondence": "STATIC_VERIFIED",
    "local_libero_source_fingerprints": "STATIC_VERIFIED",
    "local_libero_git_commit": (
        "LOCAL_REVISION_RECORDED"
        if git_info["head_commit"]
        else "UNAVAILABLE"
    ),
    "historical_episode_git_revision": "UNVERIFIED",
    "historical_episode_bddl_identity": "UNVERIFIED",
    "historical_episode_dependency_versions": "UNVERIFIED",
    "runtime_coordinate_frame_parity": "UNVERIFIED",
    "historical_simulator_reconstruction": "UNVERIFIED",
}

for key, value in historical_evidence.items():
    print(key + ":", value)

print("PASS: local and historical identities kept separate")
print("PASS: historical identity dependencies remain OPEN")


section("6. SAVE STRUCTURED BLOCK 4M EVIDENCE")

evidence = {
    "research_day": 39,
    "block": 4,
    "substep": "historical_source_task_provenance",
    "baseline_commit": BASELINE,
    "recorded_at": datetime.now().astimezone().isoformat(),
    "status": "STATIC_HISTORICAL_PROVENANCE_AUDIT_COMPLETED",
    "prior_block4l_verified": True,
    "candidate_bddl_path": str(bddl_path),
    "candidate_bddl_sha256": BDDL_SHA256,
    "recorded_xml_sha256": XML_SHA256,
    "candidate_bddl_section_markers": sections,
    "libero_source_root": str(source_root),
    "local_source_sha256": source_hashes,
    "local_git_provenance": git_info,
    "candidate_file_snapshot_results": snapshot_results,
    "candidate_file_count": len(snapshot_results),
    "git_tracked_candidate_file_count": tracked_count,
    "git_head_matching_file_count": matching_head_count,
    "historical_identity_assessment": historical_evidence,
    "reconstruction_dependency_count": len(nodes),
    "local_static_fingerprints_verified": True,
    "local_git_metadata_inspected": True,
    "historical_libero_source_identity_verified": False,
    "historical_bddl_identity_verified": False,
    "historical_episode_dependency_versions_verified": False,
    "runtime_coordinate_frame_equivalence_verified": False,
    "runtime_initialization_parity_verified": False,
    "dynamic_evaluation_input_safety_verified": False,
    "controller_action_compatibility_verified": False,
    "global_policy_input_enforcement_verified": False,
    "global_adapter_enforcement_verified": False,
    "non_oracle_reasoning_generator_verified": False,
    "original_hdf5_opened": False,
    "original_observation_values_read": False,
    "original_state_values_read": False,
    "original_init_state_values_read": False,
    "expert_action_values_read": False,
    "libero_runtime_modules_imported": False,
    "simulator_model_loaded": False,
    "simulator_environment_created": False,
    "simulator_actions_executed": False,
    "model_weights_loaded": False,
    "policy_inference_executed": False,
    "packages_installed_or_modified": False,
    "action_adapter_authorized": False,
    "live_rollout_authorized": False,
    "libero_task_success_evaluated": False,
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

with (ROOT / OUTPUT).open(
    "x", encoding="utf-8"
) as stream:
    json.dump(evidence, stream, indent=2)
    stream.write("\n")

require(
    status() == {
        "?? " + SCRIPT,
        "?? " + OUTPUT,
    },
    "Unexpected research artifact scope",
)

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Git baseline unexpectedly changed",
)

section("DAY 39 BLOCK 4M — RESEARCH STATUS")

print("PASS: Block 4M evidence saved")
print("PASS: exactly two untracked research artifacts")
print("PASS: previous committed research unchanged")
print("PASS: original demonstration HDF5 not opened")
print("PASS: no LIBERO/MuJoCo runtime executed")
print("PASS: no demonstration observation/state/action values read")
print("PASS: historical task/source identity UNVERIFIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")
print("PASS: LIBERO rollout NOT AUTHORIZED")
print("PASS: runtime action adapter NOT AUTHORIZED")
print("PASS: adapter conditioning DENIED")
print("PASS: optimizer steps ZERO")
print("PASS: training readiness FALSE")
print("PASS: commit and push deferred for review")

section("DAY 39 BLOCK 4M PROVENANCE AUDIT COMPLETE")
