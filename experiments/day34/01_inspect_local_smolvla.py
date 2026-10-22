"""Day 34 Block 1 — local LeRobot/SmolVLA inspection.

Inspect installed package metadata, actual Python source paths,
SmolVLA classes, and candidate policy interfaces.

Read-only with respect to installed packages, repository sources,
datasets, and model checkpoints.

No policy imports, checkpoint loading, inference, hooks,
optimizer creation, downloads, or training.
"""

from pathlib import Path
from datetime import datetime
import ast
import importlib.metadata
import importlib.util
import json
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "c0ecde9"

SCRIPT = (
    "experiments/day34/"
    "01_inspect_local_smolvla.py"
)

MAX_SOURCE_FILES = 3000
MAX_FILE_BYTES = 2 * 1024 * 1024

SEARCH_TERMS = (
    "smolvla",
    "smol_vla",
    "smol-vla",
)

INTERESTING_METHODS = {
    "__init__",
    "forward",
    "select_action",
    "predict_action_chunk",
    "from_pretrained",
    "reset",
    "generate",
    "generate_actions",
    "prepare_images",
    "prepare_state",
    "preprocess",
    "postprocess",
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


def git_status():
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


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


def function_signature(node):
    args = node.args

    positional = (
        list(args.posonlyargs)
        + list(args.args)
    )

    names = [arg.arg for arg in positional]

    if args.vararg is not None:
        names.append("*" + args.vararg.arg)

    names += [
        arg.arg
        for arg in args.kwonlyargs
    ]

    if args.kwarg is not None:
        names.append("**" + args.kwarg.arg)

    return (
        node.name
        + "("
        + ", ".join(names)
        + ")"
    )


def definitions_from_source(text):
    tree = ast.parse(text)

    discovered = []

    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            methods = []

            for child in node.body:
                if isinstance(
                    child,
                    (
                        ast.FunctionDef,
                        ast.AsyncFunctionDef,
                    ),
                ):
                    if child.name in INTERESTING_METHODS:
                        methods.append(
                            function_signature(child)
                        )

            discovered.append({
                "type": "class",
                "name": node.name,
                "line": node.lineno,
                "methods": methods,
            })

        elif isinstance(
            node,
            (
                ast.FunctionDef,
                ast.AsyncFunctionDef,
            ),
        ):
            if (
                node.name in INTERESTING_METHODS
                or "smol" in node.name.lower()
            ):
                discovered.append({
                    "type": "function",
                    "name": node.name,
                    "line": node.lineno,
                    "signature": function_signature(node),
                })

    return discovered


section("DAY 34 BLOCK 1 — LOCAL SMOLVLA INSTALLATION AUDIT")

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
    "Repository not synchronized",
)

require(
    git_status() == {"?? " + SCRIPT},
    "Unexpected repository modifications: "
    + repr(sorted(git_status())),
)

require(
    not git("diff", "--cached", "--name-only"),
    "Unexpected staged changes",
)

ast.parse(
    (ROOT / SCRIPT).read_text(encoding="utf-8")
)

print("PASS: Day 33 closing commit verified")
print("PASS: repository synchronized")
print("PASS: only Day 34 audit script is untracked")
print(
    "Audit executed:",
    datetime.now().astimezone().isoformat(),
)


section("1. VERIFY DAY 33 RESEARCH BASELINE")

final_path = (
    ROOT / "outputs/day33/04_final_gate_review.json"
)

require(
    final_path.is_file(),
    "Missing Day 33 final research evidence",
)

day33 = json.loads(
    final_path.read_text(encoding="utf-8")
)

require(
    day33["status"] ==
    "DAY33_EVIDENCE_REVIEW_PASSED",
    "Day 33 evidence review incomplete",
)

require(
    day33["completed_blocks"] == [1, 2, 3, 4],
    "Day 33 closure incomplete",
)

require(
    day33["total_negative_tests_passed"] == 181,
    "Day 33 test count mismatch",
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
        "Previous scientific restriction changed: " + field,
    )

require(
    day33["optimizer_steps"] == 0,
    "Unexpected previous optimizer steps",
)

for gate in ("G5", "G6", "G7"):
    require(
        day33["gates"][gate] == "UNVERIFIED",
        "Previous gate unexpectedly promoted: " + gate,
    )

print("PASS: Day 33 final evidence verified")
print("PASS: 181 recorded negative-test executions")
print("PASS: adapter conditioning remains DENIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")
print("PASS: optimizer steps remain ZERO")


section("2. INSPECT PYTHON ENVIRONMENT")

print("Python executable:", sys.executable)
print("Python version:", sys.version.split()[0])
print("Conda environment:", os.environ.get("CONDA_DEFAULT_ENV"))
print("Conda prefix:", os.environ.get("CONDA_PREFIX"))

versions = {}

for name in (
    "torch",
    "transformers",
    "lerobot",
):
    try:
        versions[name] = (
            importlib.metadata.version(name)
        )
    except importlib.metadata.PackageNotFoundError:
        versions[name] = None

    print(f"{name}: {versions[name]}")

require(
    versions["lerobot"] is not None,
    "LeRobot distribution not found",
)

print("PASS: installed LeRobot distribution detected")


section("3. INSPECT LEROBOT DISTRIBUTION METADATA")

distribution = importlib.metadata.distribution(
    "lerobot"
)

print("Distribution name:", distribution.metadata.get("Name"))
print("Distribution version:", distribution.version)
print(
    "Distribution location:",
    distribution.locate_file(""),
)

files = list(distribution.files or [])

print("Files listed in distribution metadata:", len(files))

metadata_matches = sorted(
    str(item)
    for item in files
    if any(
        term in str(item).lower()
        for term in SEARCH_TERMS
    )
)

print(
    "SmolVLA-related metadata file matches:",
    len(metadata_matches),
)

for name in metadata_matches[:25]:
    print("  ", name)

if len(metadata_matches) > 25:
    print(
        "Additional metadata matches:",
        len(metadata_matches) - 25,
    )

direct_url_text = distribution.read_text(
    "direct_url.json"
)

if direct_url_text:
    try:
        direct_url = json.loads(direct_url_text)

        editable = (
            direct_url.get("dir_info", {})
            .get("editable", False)
        )

        print("Editable installation declared:", editable)
        print(
            "Direct installation source:",
            direct_url.get("url", "NOT PROVIDED"),
        )
    except (ValueError, TypeError):
        print("Direct URL metadata: NOT PARSEABLE")
else:
    print("Direct URL metadata: NOT PROVIDED")

print(
    "NOTE: distribution file listings can omit "
    "editable source files."
)


section("4. LOCATE THE ACTUAL IMPORTABLE PACKAGE ROOT")

# Top-level module lookup only.
# No SmolVLA module or policy is imported.
spec = importlib.util.find_spec("lerobot")

package_roots = []

if spec is None:
    print("Top-level lerobot import specification: NOT FOUND")
else:
    print("Top-level module origin:", spec.origin)

    if spec.submodule_search_locations:
        for location in spec.submodule_search_locations:
            path = Path(location)

            if path.is_dir() and not path.is_symlink():
                package_roots.append(path.resolve())

    print("Package root count:", len(package_roots))

    for path in package_roots:
        print("Package root:", path)

# Fallback location is inspected only if it is a real
# package directory and was not already discovered.
fallback = Path(
    distribution.locate_file("lerobot")
)

if (
    fallback.is_dir()
    and not fallback.is_symlink()
    and fallback.resolve() not in package_roots
):
    package_roots.append(fallback.resolve())

require(
    package_roots,
    "No inspectable LeRobot package root found",
)

print("PASS: at least one package root identified")


section("5. INSPECT EXPECTED POLICY DIRECTORIES")

expected_subpaths = (
    "policies",
    "policies/smolvla",
    "common/policies",
    "common/policies/smolvla",
    "configs",
    "processor",
    "processors",
)

for package_root in package_roots:
    print("\nPACKAGE ROOT:", package_root)

    for relative in expected_subpaths:
        path = package_root / relative

        if path.is_dir() and not path.is_symlink():
            status_text = "DIRECTORY PRESENT"
        elif path.is_file() and not path.is_symlink():
            status_text = "FILE PRESENT"
        else:
            status_text = "NOT FOUND"

        print(f"  {relative}: {status_text}")


section("6. WALK ACTUAL INSTALLED PYTHON SOURCE")

source_files = []
scan_truncated = False

ignored_directories = {
    "__pycache__",
    ".git",
    ".tox",
    ".mypy_cache",
    ".pytest_cache",
}

for package_root in package_roots:
    for directory, names, filenames in os.walk(
        package_root,
        topdown=True,
        followlinks=False,
    ):
        names[:] = sorted(
            name
            for name in names
            if name not in ignored_directories
            and not (Path(directory) / name).is_symlink()
        )

        for filename in sorted(filenames):
            if not filename.endswith(".py"):
                continue

            path = Path(directory) / filename

            if path.is_symlink():
                continue

            source_files.append(
                (package_root, path)
            )

            if len(source_files) >= MAX_SOURCE_FILES:
                scan_truncated = True
                break

        if scan_truncated:
            break

    if scan_truncated:
        break

print("Installed Python files inventoried:", len(source_files))
print("Source inventory truncated:", scan_truncated)

require(
    source_files,
    "No installed LeRobot Python source files found",
)

print(
    "NOTE: source discovery is limited to the "
    "identified package roots."
)


section("7. IDENTIFY SMOLVLA SOURCE CANDIDATES")

candidates = []
read_errors = []
oversized_files = 0

for package_root, path in source_files:
    relative = str(
        path.relative_to(package_root)
    )

    try:
        if path.stat().st_size > MAX_FILE_BYTES:
            oversized_files += 1
            continue

        source_text = path.read_text(
            encoding="utf-8"
        )

    except (OSError, UnicodeError) as error:
        read_errors.append({
            "file": relative,
            "error": type(error).__name__,
        })
        continue

    lower_path = relative.lower()
    lower_source = source_text.lower()

    path_match = any(
        term in lower_path
        for term in SEARCH_TERMS
    )

    source_match = any(
        term in lower_source
        for term in SEARCH_TERMS
    )

    if not (path_match or source_match):
        continue

    candidate = {
        "relative_path": relative,
        "absolute_path": str(path),
        "path_match": path_match,
        "source_match": source_match,
        "line_count": len(source_text.splitlines()),
        "definitions": [],
        "parse_error": None,
    }

    try:
        candidate["definitions"] = (
            definitions_from_source(source_text)
        )
    except SyntaxError as error:
        candidate["parse_error"] = str(error)

    candidates.append(candidate)

print("SmolVLA candidate Python files:", len(candidates))
print("Oversized source files skipped:", oversized_files)
print("Source read errors:", len(read_errors))

for error in read_errors[:10]:
    print("READ ERROR:", error)

for candidate in candidates[:35]:
    print("\nSOURCE:", candidate["relative_path"])
    print("Absolute path:", candidate["absolute_path"])
    print("Path name match:", candidate["path_match"])
    print("Source text match:", candidate["source_match"])
    print("Lines:", candidate["line_count"])

    if candidate["parse_error"]:
        print("Parse error:", candidate["parse_error"])
        continue

    definitions = candidate["definitions"]

    smol_definitions = [
        definition
        for definition in definitions
        if "smol" in definition["name"].lower()
    ]

    shown = smol_definitions or definitions[:6]

    for definition in shown[:12]:
        print(
            " ",
            definition["type"],
            definition["name"],
            "at line",
            definition["line"],
        )

        for method in definition.get("methods", [])[:12]:
            print("    ", method)

        if "signature" in definition:
            print("    ", definition["signature"])

if len(candidates) > 35:
    print(
        "\nAdditional candidate files:",
        len(candidates) - 35,
    )

print(
    "NOTE: source-text matches may be imports, "
    "comments or documentation, not implementations."
)


section("8. INSPECT CANDIDATE POLICY API DEFINITIONS")

policy_classes = []

for candidate in candidates:
    for definition in candidate["definitions"]:
        if definition["type"] != "class":
            continue

        if "smol" not in definition["name"].lower():
            continue

        policy_classes.append({
            "file": candidate["relative_path"],
            "class": definition["name"],
            "line": definition["line"],
            "methods": definition["methods"],
        })

print("SmolVLA-named class definitions:", len(policy_classes))

for item in policy_classes:
    print("\nCLASS:", item["class"])
    print("File:", item["file"])
    print("Line:", item["line"])

    for method in item["methods"]:
        print("  Method:", method)

if not policy_classes:
    print(
        "No SmolVLA-named class definition was identified "
        "by this bounded source scan."
    )

print(
    "NOTE: AST-discovered classes establish source "
    "presence only, not import or inference success."
)


section("9. REPORT INSTALLATION FEASIBILITY")

print("LeRobot version:", versions["lerobot"])
print("Package roots:", len(package_roots))
print("Python source files inventoried:", len(source_files))
print("Source scan truncated:", scan_truncated)
print("SmolVLA candidate files:", len(candidates))
print("SmolVLA-named class definitions:", len(policy_classes))

if policy_classes:
    print(
        "PRELIMINARY RESULT: SmolVLA source classes "
        "were identified locally."
    )
elif candidates:
    print(
        "PRELIMINARY RESULT: SmolVLA-related source "
        "references were identified, but no matching "
        "top-level class definition was confirmed."
    )
else:
    print(
        "PRELIMINARY RESULT: No SmolVLA candidates "
        "were found within inspected installed sources."
    )

print()
print("Actual SmolVLA module import: NOT TESTED")
print("SmolVLA checkpoint availability: NOT TESTED")
print("SmolVLA processor functionality: NOT TESTED")
print("Full policy inference: NOT EXECUTED")
print("Policy action generation: NOT PERFORMED")
print("Non-oracle reasoning generator: UNVERIFIED")
print("Oracle-free inference data flow: UNVERIFIED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("10. VERIFY READ-ONLY RESEARCH SCOPE")

require(
    git_status() == {"?? " + SCRIPT},
    "Unexpected repository modifications: "
    + repr(sorted(git_status())),
)

require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "Repository synchronization changed",
)

print("PASS: only Block 1 audit script is untracked")
print("PASS: no research source modification")
print("PASS: no dataset modification")
print("PASS: no model checkpoint loading")
print("PASS: no policy forward execution")
print("PASS: no adapter forward-hook registration")
print("PASS: no optimizer or training")

print("Block 1: AUDITED; EVIDENCE CLOSURE PENDING")

section("DAY 34 BLOCK 1 INSTALLATION AUDIT COMPLETE")
