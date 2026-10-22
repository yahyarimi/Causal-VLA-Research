"""Day 34 Block 1 — reproducible SmolVLA installation audit closure.

Revalidates installed package source availability using
metadata and static Python source inspection only.

Creates a structured JSON evidence record and research note,
then commits and pushes exactly four research artifacts.

No SmolVLA model imports, checkpoint loading, inference,
adapter injection, optimizer creation, or training.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
import ast
import importlib.metadata
import importlib.util
import json
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "c0ecde9"

AUDIT = "experiments/day34/01_inspect_local_smolvla.py"
CLOSURE = "experiments/day34/01_close_smolvla_installation_audit.py"
EVIDENCE = "outputs/day34/01_smolvla_installation_audit.json"
NOTE = "notes/day34_block1_smolvla_installation_audit.md"

ARTIFACTS = {AUDIT, CLOSURE, EVIDENCE, NOTE}

SEARCH_TERMS = ("smolvla", "smol_vla", "smol-vla")

CORE_MODULES = {
    "configuration":
        "policies/smolvla/configuration_smolvla.py",
    "policy":
        "policies/smolvla/modeling_smolvla.py",
    "processor":
        "policies/smolvla/processor_smolvla.py",
    "vlm_expert":
        "policies/smolvla/smolvlm_with_expert.py",
    "pretrained":
        "policies/pretrained.py",
}

EXPECTED_DEFINITIONS = {
    "configuration": "SmolVLAConfig",
    "policy": "SmolVLAPolicy",
    "processor": "make_smolvla_pre_post_processors",
    "vlm_expert": "SmolVLMWithExpertModel",
    "pretrained": "PreTrainedPolicy",
}

EXPECTED_POLICY_METHODS = {
    "__init__",
    "reset",
    "forward",
    "select_action",
    "predict_action_chunk",
    "prepare_images",
    "prepare_state",
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def git(*args):
    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
        text=True,
    ).strip()


def run_git(*args):
    subprocess.run(
        ["git", *args],
        cwd=ROOT,
        check=True,
    )


def status():
    return set(
        subprocess.check_output(
            [
                "git",
                "status",
                "--porcelain",
                "--untracked-files=all",
            ],
            cwd=ROOT,
            text=True,
        ).splitlines()
    )


def sha256_file(path):
    h = sha256()
    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1048576),
            b"",
        ):
            h.update(chunk)
    return h.hexdigest()


def section(name):
    print("\n" + "=" * 68)
    print(name)
    print("=" * 68)


def write_new(relative, content):
    path = ROOT / relative
    require(
        not path.exists() and not path.is_symlink(),
        "Refusing to overwrite: " + relative,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(content.rstrip("\n") + "\n")


def top_level_definitions(tree):
    return {
        node.name: node
        for node in tree.body
        if isinstance(
            node,
            (
                ast.ClassDef,
                ast.FunctionDef,
                ast.AsyncFunctionDef,
            ),
        )
    }


section("DAY 34 BLOCK 1 — SMOLVLA INSTALLATION AUDIT CLOSURE")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Day 33 closing commit",
)
require(
    git("branch", "--show-current") == "main",
    "Expected main branch",
)
require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "Git repository is not synchronized",
)
require(
    git("config", "user.email") == "yahyarimi01@gmail.com",
    "Unexpected Git author identity",
)
require(
    not git("diff", "--cached", "--name-only"),
    "Unexpected staged changes",
)

expected_initial = {
    "?? " + AUDIT,
    "?? " + CLOSURE,
}

require(
    status() == expected_initial,
    "Unexpected working-tree changes: " + repr(sorted(status())),
)

for relative in (AUDIT, CLOSURE):
    ast.parse(
        (ROOT / relative).read_text(encoding="utf-8")
    )

for relative in (EVIDENCE, NOTE):
    require(
        not (ROOT / relative).exists(),
        "Research artifact already exists: " + relative,
    )

print("PASS: Day 33 closing commit verified")
print("PASS: repository synchronized")
print("PASS: expected Git author")
print("PASS: only two Block 1 scripts are untracked")


section("1. VERIFY DAY 33 RESEARCH BASELINE")

day33_path = ROOT / "outputs/day33/04_final_gate_review.json"

require(
    day33_path.is_file(),
    "Day 33 final evidence unavailable",
)

day33 = json.loads(
    day33_path.read_text(encoding="utf-8")
)

require(
    day33["status"] == "DAY33_EVIDENCE_REVIEW_PASSED",
    "Day 33 final research not verified",
)
require(
    day33["completed_blocks"] == [1, 2, 3, 4],
    "Day 33 block closure incomplete",
)
require(
    day33["total_negative_tests_passed"] == 181,
    "Previous test evidence mismatch",
)

for field in (
    "non_oracle_reasoning_generator_verified",
    "runtime_instruction_authenticated",
    "full_smolvla_integration_verified",
    "global_adapter_enforcement_verified",
    "adapter_conditioning_authorized",
    "training_readiness",
    "training_performed",
):
    require(
        day33[field] is False,
        "Unexpected previous scientific claim: " + field,
    )

require(
    day33["optimizer_steps"] == 0,
    "Previous optimizer steps not zero",
)

for gate in ("G5", "G6", "G7"):
    require(
        day33["gates"][gate] == "UNVERIFIED",
        "Unexpected gate promotion: " + gate,
    )

print("PASS: Day 33 final research evidence verified")
print("PASS: 181 previous negative-test executions")
print("PASS: adapter authorization remains fail-closed")
print("PASS: G5/G6/G7 remain UNVERIFIED")


section("2. VERIFY INSTALLED ENVIRONMENT METADATA")

versions = {}

for name in ("torch", "transformers", "lerobot"):
    try:
        versions[name] = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        versions[name] = None

require(
    versions["lerobot"] == "0.6.1",
    "LeRobot version differs from initial inspection",
)

distribution = importlib.metadata.distribution("lerobot")

metadata_files = list(distribution.files or [])

metadata_matches = [
    str(item)
    for item in metadata_files
    if any(
        term in str(item).lower()
        for term in SEARCH_TERMS
    )
]

require(
    len(metadata_files) == 28,
    "Distribution metadata inventory changed",
)

require(
    not metadata_matches,
    "Metadata matches differ from initial audit",
)

direct_url_text = distribution.read_text("direct_url.json")

require(
    direct_url_text is not None,
    "Editable installation metadata missing",
)

direct_url = json.loads(direct_url_text)

require(
    direct_url.get("dir_info", {}).get("editable") is True,
    "Expected editable installation",
)

source_url = direct_url.get("url")

require(
    isinstance(source_url, str)
    and source_url.startswith("file://"),
    "Expected local editable installation URL",
)

print("PASS: LeRobot 0.6.1 verified")
print("PASS: editable installation verified")
print("PASS: 28 distribution metadata entries")
print("PASS: zero SmolVLA metadata-path matches")
print("Editable source:", source_url)


section("3. VERIFY IMPORTABLE PACKAGE SOURCE LOCATION")

# This checks only the top-level package specification.
# SmolVLA policy modules are not imported.
spec = importlib.util.find_spec("lerobot")

require(
    spec is not None and spec.submodule_search_locations,
    "LeRobot package specification unavailable",
)

roots = [
    Path(location).resolve()
    for location in spec.submodule_search_locations
    if Path(location).is_dir()
]

require(
    len(roots) == 1,
    "Unexpected package-root inventory",
)

package_root = roots[0]

require(
    package_root.is_dir()
    and package_root.name == "lerobot",
    "Unexpected LeRobot source root",
)

require(
    (
        package_root / "policies" / "smolvla"
    ).is_dir(),
    "SmolVLA source directory missing",
)

print("PASS: actual LeRobot source root found")
print("Root:", package_root)
print("PASS: policies/smolvla directory exists")


section("4. REPRODUCE ACTUAL SOURCE INVENTORY")

python_files = []

ignored = {
    "__pycache__",
    ".git",
    ".tox",
    ".mypy_cache",
    ".pytest_cache",
}

for directory, names, filenames in os.walk(
    package_root,
    topdown=True,
    followlinks=False,
):
    names[:] = sorted(
        name for name in names
        if name not in ignored
        and not (Path(directory) / name).is_symlink()
    )

    for name in sorted(filenames):
        path = Path(directory) / name

        if name.endswith(".py") and not path.is_symlink():
            python_files.append(path)

require(
    len(python_files) == 490,
    "Installed Python source inventory changed",
)

print("PASS: 490 installed Python source files found")
print("PASS: no source-tree modification performed")


section("5. REPRODUCE SMOLVLA SOURCE DISCOVERY")

candidates = []
parse_errors = []
named_classes = []

for path in python_files:
    require(
        path.stat().st_size <= 2 * 1024 * 1024,
        "Unexpected oversized Python source: " + str(path),
    )

    source = path.read_text(encoding="utf-8")
    relative = str(path.relative_to(package_root))

    path_match = any(
        term in relative.lower()
        for term in SEARCH_TERMS
    )
    source_match = any(
        term in source.lower()
        for term in SEARCH_TERMS
    )

    if not (path_match or source_match):
        continue

    item = {
        "relative_path": relative,
        "path_match": path_match,
        "source_match": source_match,
        "sha256": sha256_file(path),
    }

    try:
        tree = ast.parse(source)
        item["parse_success"] = True

        for node in tree.body:
            if (
                isinstance(node, ast.ClassDef)
                and "smol" in node.name.lower()
            ):
                named_classes.append({
                    "file": relative,
                    "name": node.name,
                    "line": node.lineno,
                })

    except SyntaxError as error:
        item["parse_success"] = False
        parse_errors.append({
            "file": relative,
            "error": str(error),
        })

    candidates.append(item)

require(
    len(candidates) == 14,
    "SmolVLA candidate inventory changed",
)

require(
    not parse_errors,
    "SmolVLA candidate source parsing errors found",
)

expected_classes = {
    "SmolVLAConfig",
    "SmolVLAPolicy",
    "SmolVLMWithExpertModel",
}

require(
    len(named_classes) == 3
    and {item["name"] for item in named_classes}
    == expected_classes,
    "Unexpected SmolVLA class inventory",
)

print("PASS: 14 SmolVLA-related Python source files")
print("PASS: zero candidate Python parsing errors")
print("PASS: three SmolVLA-named class definitions")

for item in named_classes:
    print("PASS:", item["name"], "in", item["file"])


section("6. VERIFY KEY POLICY AND PROCESSOR INTERFACES")

module_evidence = {}

for label, relative in CORE_MODULES.items():
    path = package_root / relative

    require(
        path.is_file() and not path.is_symlink(),
        "Missing source module: " + relative,
    )

    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text)
    definitions = top_level_definitions(tree)

    expected_definition = EXPECTED_DEFINITIONS[label]

    require(
        expected_definition in definitions,
        "Missing interface: " + expected_definition,
    )

    node = definitions[expected_definition]

    method_names = []

    if isinstance(node, ast.ClassDef):
        method_names = [
            child.name
            for child in node.body
            if isinstance(
                child,
                (ast.FunctionDef, ast.AsyncFunctionDef),
            )
        ]

    module_evidence[label] = {
        "relative_path": relative,
        "sha256": sha256_file(path),
        "expected_definition": expected_definition,
        "methods": method_names,
    }

    print("PASS:", expected_definition)

require(
    EXPECTED_POLICY_METHODS.issubset(
        set(module_evidence["policy"]["methods"])
    ),
    "SmolVLA policy method inventory incomplete",
)

require(
    {"forward", "select_action", "predict_action_chunk"}
    .issubset(set(module_evidence["pretrained"]["methods"])),
    "PreTrainedPolicy methods incomplete",
)

print("PASS: SmolVLAPolicy.select_action identified")
print("PASS: SmolVLAPolicy.predict_action_chunk identified")
print("PASS: SmolVLAPolicy.forward identified")
print("PASS: task/image/state interface methods present")
print("PASS: processor factory present")
print("NOTE: these are static source definitions, not tested imports")


section("7. VERIFY RESEARCH LIMITATIONS")

scientific_flags = {
    "actual_smolvla_import_verified": False,
    "checkpoint_availability_verified": False,
    "checkpoint_loaded": False,
    "processor_execution_verified": False,
    "full_policy_forward_verified": False,
    "policy_actions_generated": False,
    "non_oracle_reasoning_generator_verified": False,
    "oracle_free_runtime_dataflow_verified": False,
    "live_causal_availability_verified": False,
    "runtime_instruction_authenticated": False,
    "full_smolvla_integration_verified": False,
    "global_adapter_enforcement_verified": False,
    "adapter_conditioning_authorized": False,
    "training_readiness": False,
    "training_performed": False,
}

require(
    all(value is False for value in scientific_flags.values()),
    "Unsupported scientific claim",
)

print("SmolVLA source availability: VERIFIED")
print("SmolVLA imports: UNVERIFIED")
print("Checkpoint availability: UNVERIFIED")
print("Full SmolVLA inference: UNVERIFIED")
print("Non-oracle reasoning generator: UNVERIFIED")
print("Runtime instruction authenticity: UNVERIFIED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("8. CREATE STRUCTURED AUDIT EVIDENCE")

recorded_at = datetime.now().astimezone().isoformat()

evidence = {
    "research_day": 34,
    "block": 1,
    "execution_recorded_at": recorded_at,
    "baseline_commit": BASELINE,
    "status": "LOCAL_SMOLVLA_SOURCE_AUDIT_PASSED",

    "environment": {
        "python_executable": sys.executable,
        "python_version": sys.version.split()[0],
        "conda_environment": os.getenv("CONDA_DEFAULT_ENV"),
        "versions": versions,
    },

    "lerobot_editable_installation": True,
    "lerobot_editable_source_url": source_url,
    "lerobot_source_root": str(package_root),
    "distribution_metadata_file_count": len(metadata_files),
    "smolvla_metadata_path_matches": len(metadata_matches),

    "installed_python_files_inspected": len(python_files),
    "source_scan_truncated": False,
    "smolvla_related_python_files": len(candidates),
    "smolvla_named_class_count": len(named_classes),
    "smolvla_named_classes": named_classes,
    "smolvla_candidate_source_inventory": candidates,
    "key_module_interfaces": module_evidence,

    "smolvla_source_available": True,
    "package_metadata_was_incomplete_for_editable_source": True,
    "source_definitions_prove_importability": False,

    **scientific_flags,

    "gates": {
        "G5": "UNVERIFIED",
        "G6": "UNVERIFIED",
        "G7": "UNVERIFIED",
    },

    "optimizer_steps": 0,

    "prior_day33_evidence_sha256":
        sha256_file(day33_path),
    "audit_script_sha256":
        sha256_file(ROOT / AUDIT),
}

write_new(
    EVIDENCE,
    json.dumps(evidence, indent=2),
)

print("PASS: structured Block 1 evidence saved")


section("9. CREATE BLOCK 1 RESEARCH NOTE")

note = f"""# Day 34 Block 1 — Local SmolVLA Installation Audit

**Audit recorded:** {recorded_at}

**Starting Git commit:** `{BASELINE}`

## Research Objective

Determine whether SmolVLA is present in the installed
LeRobot environment and identify actual source interfaces
without importing or executing the policy.

## Installation Findings

LeRobot **{versions['lerobot']}** is installed in editable mode.

Editable source location:

`{package_root}`

The distribution metadata lists **{len(metadata_files)}**
files and contains **{len(metadata_matches)}** SmolVLA
path matches.

The actual package source inventory contains
**{len(python_files)}** Python files.

This explains the misleading metadata result
from Day 33: an editable installation can expose
source files not enumerated in distribution metadata.

## SmolVLA Source Evidence

- SmolVLA-related candidate Python files:
  **{len(candidates)}**
- Candidate syntax parsing failures: **ZERO**
- SmolVLA-named class definitions:
  **{len(named_classes)}**

Identified classes:

- `SmolVLAConfig`
- `SmolVLAPolicy`
- `SmolVLMWithExpertModel`

Verified static policy method definitions:

- `SmolVLAPolicy.select_action`
- `SmolVLAPolicy.predict_action_chunk`
- `SmolVLAPolicy.forward`
- `SmolVLAPolicy.prepare_images`
- `SmolVLAPolicy.prepare_state`

Also located the SmolVLA processor factory
and the general `PreTrainedPolicy` interface.

## Scientific Interpretation

**SmolVLA source availability is established.**

The previous zero-match distribution metadata
result should not be interpreted as an absent model.

However, source presence does not prove:

- Successful Python imports.
- Checkpoint existence or compatibility.
- Processor configuration correctness.
- Successful policy forward execution.
- Valid robot action generation.
- A non-oracle reasoning generator.
- Oracle-free inference-time data flow.

These questions require separate experiments.

## Experimental Restrictions

No SmolVLA model was imported or instantiated.

No checkpoint was loaded or downloaded.

No policy action was generated.

No adapter-conditioning operation was authorized.

No optimizer was created and no training occurred.

## Gate Status

- SmolVLA source availability: **VERIFIED**
- SmolVLA policy import: **UNVERIFIED**
- SmolVLA checkpoint availability: **UNVERIFIED**
- SmolVLA processor execution: **UNVERIFIED**
- Full SmolVLA inference: **UNVERIFIED**
- Non-oracle reasoning generator: **UNVERIFIED**
- Runtime instruction authenticity: **UNVERIFIED**
- Global adapter enforcement: **UNVERIFIED**
- Adapter conditioning: **DENIED**
- G5/G6/G7: **UNVERIFIED**
- Training readiness: **FALSE**
- Optimizer steps: **ZERO**
- Learned training: **NOT PERFORMED**

## Artifact Integrity

- Source-audit script SHA-256:
  `{sha256_file(ROOT / AUDIT)}`
- Structured evidence SHA-256:
  `{sha256_file(ROOT / EVIDENCE)}`

## Next Research Activity

Day 34 Block 2 will inspect local checkpoint
availability, policy configuration requirements,
task and observation schemas, and processor interfaces.

It should distinguish import compatibility from
checkpoint availability and functional inference.

No actual reasoning-conditioned inference should
be authorized merely because the policy source
files are present.
"""

write_new(NOTE, note)

print("PASS: Block 1 research note saved")


section("10. VERIFY EXACT ARTIFACT SCOPE")

expected_status = {
    "?? " + relative
    for relative in ARTIFACTS
}

require(
    status() == expected_status,
    "Unexpected working-tree modifications: "
    + repr(sorted(status())),
)

for relative in sorted(ARTIFACTS):
    path = ROOT / relative
    require(
        path.is_file()
        and not path.is_symlink()
        and path.stat().st_size > 0,
        "Missing artifact: " + relative,
    )
    print("PASS:", relative)

print("PASS: exactly four research artifacts verified")
print("PASS: no unrelated source modifications")


section("11. STAGE AND VALIDATE")

run_git("add", "--", *sorted(ARTIFACTS))

staged = set(
    git("diff", "--cached", "--name-only").splitlines()
)

require(
    staged == ARTIFACTS,
    "Unexpected staged files",
)

run_git("diff", "--cached", "--check")
run_git("diff", "--cached", "--stat")

print("PASS: exactly four research artifacts staged")
print("PASS: Git whitespace validation")


section("12. COMMIT DAY 34 BLOCK 1")

run_git(
    "commit",
    "-m",
    "Day 34 Block 1: verify local SmolVLA source availability",
)

commit = git("rev-parse", "--short", "HEAD")

print("PASS: Block 1 committed")
print("Commit:", commit)


section("13. PUSH TO PRIVATE GITHUB")

run_git("push", "origin", "main")

require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "Repository synchronization failed",
)

require(
    not status(),
    "Working tree not clean",
)

print("PASS: pushed to private GitHub")
print("PASS: HEAD equals origin/main")
print("PASS: working tree clean")


section("DAY 34 RESEARCH STATUS")

print("Block 1: CLOSED")
print("Block 2: PENDING")
print("Block 3: PENDING")
print("Block 4: PENDING")
print("Commit:", commit)

print("Installed LeRobot Python files:", len(python_files))
print("SmolVLA-related Python files:", len(candidates))
print("SmolVLA named classes:", len(named_classes))

print("SmolVLA source availability: VERIFIED")
print("SmolVLA imports: UNVERIFIED")
print("Checkpoint availability: UNVERIFIED")
print("Full SmolVLA inference: UNVERIFIED")
print("Non-oracle reasoning generator: UNVERIFIED")
print("Oracle-free runtime data flow: UNVERIFIED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")

section("DAY 34 BLOCK 1 RESEARCH CLOSURE COMPLETE")
