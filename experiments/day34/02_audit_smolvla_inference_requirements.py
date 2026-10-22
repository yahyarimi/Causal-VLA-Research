"""Day 34 Block 2 — SmolVLA inference requirements audit.

Checks:
1. Day 34 Block 1 evidence and Git baseline.
2. Installed SmolVLA policy/configuration/processor interfaces.
3. Isolated offline Python imports, without model construction.
4. Candidate local checkpoints in bounded search locations.
5. Static policy input and processor requirements.
6. Scientific restrictions and repository cleanliness.

No network downloads, policy instantiation, checkpoint loading,
policy inference, adapter injection, optimizer or training.
"""

from pathlib import Path
from collections import Counter
from datetime import datetime
import ast
import importlib.metadata
import json
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "4e36552"

SCRIPT = (
    "experiments/day34/"
    "02_audit_smolvla_inference_requirements.py"
)

POLICY_FILES = {
    "configuration":
        "policies/smolvla/configuration_smolvla.py",
    "modeling":
        "policies/smolvla/modeling_smolvla.py",
    "processor":
        "policies/smolvla/processor_smolvla.py",
    "vlm_expert":
        "policies/smolvla/smolvlm_with_expert.py",
    "pretrained":
        "policies/pretrained.py",
}

IMPORT_PROBES = (
    (
        "SmolVLAConfig",
        "lerobot.policies.smolvla.configuration_smolvla",
        "SmolVLAConfig",
    ),
    (
        "SmolVLAPolicy",
        "lerobot.policies.smolvla.modeling_smolvla",
        "SmolVLAPolicy",
    ),
    (
        "SmolVLMWithExpertModel",
        "lerobot.policies.smolvla.smolvlm_with_expert",
        "SmolVLMWithExpertModel",
    ),
    (
        "SmolVLA processor factory",
        "lerobot.policies.smolvla.processor_smolvla",
        "make_smolvla_pre_post_processors",
    ),
)

WEIGHT_EXTENSIONS = (
    ".safetensors",
    ".bin",
    ".pt",
    ".pth",
    ".ckpt",
)

MAX_WALK_FILES = 12000
MAX_WALK_DEPTH = 4


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def git(*args):
    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
        text=True,
    ).strip()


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


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


def load_json(relative):
    path = ROOT / relative

    require(
        path.is_file() and not path.is_symlink(),
        "Missing evidence: " + relative,
    )

    return json.loads(
        path.read_text(encoding="utf-8")
    )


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


def signature(node):
    args = node.args

    names = [
        a.arg
        for a in (
            list(args.posonlyargs)
            + list(args.args)
        )
    ]

    if args.vararg:
        names.append("*" + args.vararg.arg)

    names.extend(
        a.arg for a in args.kwonlyargs
    )

    if args.kwarg:
        names.append("**" + args.kwarg.arg)

    return (
        node.name
        + "("
        + ", ".join(names)
        + ")"
    )


def nested_methods(class_node):
    result = {}

    for node in class_node.body:
        if isinstance(
            node,
            (
                ast.FunctionDef,
                ast.AsyncFunctionDef,
            ),
        ):
            result[node.name] = node

    return result


section("DAY 34 BLOCK 2 — SMOLVLA INFERENCE REQUIREMENTS AUDIT")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Block 1 closing commit",
)

require(
    git("branch", "--show-current") == "main",
    "Expected main branch",
)

require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "Repository is not synchronized",
)

require(
    status() == {"?? " + SCRIPT},
    "Unexpected repository changes: "
    + repr(sorted(status())),
)

require(
    not git("diff", "--cached", "--name-only"),
    "Unexpected staged changes",
)

ast.parse(
    (ROOT / SCRIPT).read_text(encoding="utf-8")
)

print("PASS: Day 34 Block 1 baseline verified")
print("PASS: repository synchronized")
print("PASS: only Block 2 audit script is untracked")
print(
    "Audit time:",
    datetime.now().astimezone().isoformat(),
)


section("1. VERIFY DAY 34 BLOCK 1 EVIDENCE")

b1 = load_json(
    "outputs/day34/01_smolvla_installation_audit.json"
)

require(
    b1["research_day"] == 34
    and b1["block"] == 1,
    "Block 1 evidence identity mismatch",
)

require(
    b1["baseline_commit"] == "c0ecde9",
    "Block 1 baseline mismatch",
)

require(
    b1["status"] ==
    "LOCAL_SMOLVLA_SOURCE_AUDIT_PASSED",
    "Block 1 source audit incomplete",
)

require(
    b1["lerobot_editable_installation"] is True,
    "Expected editable LeRobot installation",
)

require(
    b1["installed_python_files_inspected"] == 490,
    "Previous source inventory mismatch",
)

require(
    b1["smolvla_related_python_files"] == 14,
    "Previous SmolVLA inventory mismatch",
)

require(
    b1["smolvla_named_class_count"] == 3,
    "Previous class inventory mismatch",
)

require(
    b1["smolvla_source_available"] is True,
    "SmolVLA source availability not established",
)

require(
    b1["optimizer_steps"] == 0,
    "Previous optimizer steps not zero",
)

for gate in ("G5", "G6", "G7"):
    require(
        b1["gates"][gate] == "UNVERIFIED",
        "Prior scientific gate unexpectedly promoted",
    )

print("PASS: Block 1 installation evidence verified")
print("PASS: editable LeRobot source confirmed")
print("PASS: SmolVLA class definitions available")
print("PASS: research authorization restrictions retained")


section("2. IDENTIFY ACTUAL INSTALLED SOURCE ROOT")

source_root = Path(
    b1["lerobot_source_root"]
)

require(
    source_root.is_dir()
    and not source_root.is_symlink(),
    "Recorded LeRobot source root unavailable",
)

require(
    (
        source_root
        / "policies"
        / "smolvla"
    ).is_dir(),
    "SmolVLA policy directory missing",
)

print("Installed source root:", source_root)

source_trees = {}

for label, relative in POLICY_FILES.items():
    path = source_root / relative

    require(
        path.is_file()
        and not path.is_symlink(),
        "Missing policy source: " + relative,
    )

    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text)

    source_trees[label] = (text, tree)

    print(
        "PASS:",
        relative,
        "| lines:",
        len(text.splitlines()),
    )

print("PASS: all five key source files parse")


section("3. INSPECT POLICY CLASS AND METHOD SIGNATURES")

model_defs = top_level_definitions(
    source_trees["modeling"][1]
)

require(
    "SmolVLAPolicy" in model_defs,
    "SmolVLAPolicy definition missing",
)

policy_class = model_defs["SmolVLAPolicy"]
policy_methods = nested_methods(policy_class)

for name in (
    "__init__",
    "forward",
    "predict_action_chunk",
    "select_action",
    "prepare_images",
    "prepare_state",
):
    require(
        name in policy_methods,
        "Expected policy method missing: " + name,
    )

    print(
        "POLICY METHOD:",
        signature(policy_methods[name]),
    )

print(
    "NOTE: methods are statically defined; "
    "actual inference is not yet verified."
)


section("4. INSPECT SMOLVLA CONFIGURATION FIELDS")

configuration_defs = top_level_definitions(
    source_trees["configuration"][1]
)

require(
    "SmolVLAConfig" in configuration_defs,
    "SmolVLAConfig definition missing",
)

configuration_class = configuration_defs["SmolVLAConfig"]

configuration_fields = []

for node in configuration_class.body:
    if isinstance(node, ast.AnnAssign):
        if isinstance(node.target, ast.Name):
            annotation = ast.unparse(
                node.annotation
            )

            configuration_fields.append({
                "name": node.target.id,
                "annotation": annotation[:160],
                "has_default": node.value is not None,
            })

print(
    "SmolVLA configuration field count:",
    len(configuration_fields),
)

for field in configuration_fields[:65]:
    print(
        "CONFIG FIELD:",
        field["name"],
        "| type:",
        field["annotation"],
        "| default:",
        field["has_default"],
    )

if len(configuration_fields) > 65:
    print(
        "Additional configuration fields:",
        len(configuration_fields) - 65,
    )


section("5. INSPECT PROCESSOR FACTORY INTERFACE")

processor_defs = top_level_definitions(
    source_trees["processor"][1]
)

factory = processor_defs.get(
    "make_smolvla_pre_post_processors"
)

require(
    isinstance(
        factory,
        (ast.FunctionDef, ast.AsyncFunctionDef),
    ),
    "SmolVLA processor factory unavailable",
)

print("PROCESSOR FACTORY:", signature(factory))

factory_source = ast.get_source_segment(
    source_trees["processor"][0],
    factory,
)

if factory_source:
    for line in factory_source.splitlines()[:65]:
        print("  ", line[:150])

print(
    "NOTE: processor source was inspected only; "
    "no processor was constructed."
)


section("6. INSPECT STATIC OBSERVATION AND TASK INPUTS")

interesting_strings = (
    "observation.state",
    "observation.images",
    "observation.environment_state",
    "task",
    "image",
    "state",
    "action",
    "attention_mask",
    "input_ids",
    "pixel_values",
)

string_matches = Counter()
literal_examples = []

for label in ("modeling", "processor", "configuration"):
    text, tree = source_trees[label]

    for node in ast.walk(tree):
        if not isinstance(node, ast.Constant):
            continue

        if not isinstance(node.value, str):
            continue

        value = node.value

        if len(value) > 160:
            continue

        low = value.lower()

        if any(
            item in low
            for item in interesting_strings
        ):
            string_matches[label] += 1

            if len(literal_examples) < 55:
                literal_examples.append({
                    "source": label,
                    "line": getattr(node, "lineno", None),
                    "value": value,
                })

for label in ("modeling", "processor", "configuration"):
    print(
        label,
        "relevant string literals:",
        string_matches[label],
    )

for item in literal_examples:
    print(
        "LITERAL:",
        item["source"],
        "line",
        item["line"],
        repr(item["value"]),
    )

print(
    "NOTE: these are static indicators, "
    "not verified runtime input keys."
)


section("7. TEST ISOLATED OFFLINE SMOLVLA IMPORTS")

# Imports happen in separate child Python processes.
# No model constructor or checkpoint loader is called.
# Explicit offline flags prevent Hugging Face network access.
# Bytecode caching is disabled to preserve source scope.

probe_code = r'''
import importlib
import json
import sys

module_name = sys.argv[1]
symbol_name = sys.argv[2]

try:
    module = importlib.import_module(module_name)
    symbol = getattr(module, symbol_name)
except Exception as error:
    print(json.dumps({
        "success": False,
        "error_type": type(error).__name__,
        "error_message": str(error)[:350],
    }))
    sys.exit(2)

print(json.dumps({
    "success": True,
    "module": module_name,
    "symbol": symbol_name,
    "symbol_type": type(symbol).__name__,
}))
'''

import_results = {}

env = os.environ.copy()

env.update({
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
    "WANDB_MODE": "disabled",
    "TOKENIZERS_PARALLELISM": "false",
})

for label, module_name, symbol_name in IMPORT_PROBES:
    print("\nIMPORT PROBE:", label)

    try:
        completed = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                probe_code,
                module_name,
                symbol_name,
            ],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )

        lines = [
            line
            for line in completed.stdout.splitlines()
            if line.strip()
        ]

        result = None

        if lines:
            try:
                result = json.loads(lines[-1])
            except json.JSONDecodeError:
                result = None

        if not isinstance(result, dict):
            result = {
                "success": False,
                "error_type": "NoStructuredResult",
                "error_message": (
                    completed.stderr[-400:]
                    if completed.stderr
                    else "No structured output"
                ),
            }

        result["exit_code"] = completed.returncode

    except subprocess.TimeoutExpired:
        result = {
            "success": False,
            "error_type": "TimeoutExpired",
            "error_message": "Offline import exceeded 60 seconds",
            "exit_code": None,
        }

    import_results[label] = result

    if result.get("success") is True:
        print("PASS: import successful")
        print("Module:", result.get("module"))
        print("Symbol:", result.get("symbol"))
    else:
        print("IMPORT NOT VERIFIED")
        print("Error type:", result.get("error_type"))
        print("Explanation:", result.get("error_message"))

print(
    "\nNOTE: successful imports do not establish "
    "checkpoint compatibility or functional inference."
)


section("8. INSPECT BOUNDED LOCAL CHECKPOINT LOCATIONS")

home = Path.home()
thesis_root = ROOT.parent

roots = [
    ROOT / "checkpoints",
    ROOT / "models",
    thesis_root / "checkpoints",
    thesis_root / "models",
    home / ".cache" / "huggingface" / "hub",
    home / ".cache" / "lerobot",
    home / ".cache" / "torch" / "hub" / "checkpoints",
]

for env_name in ("HF_HOME", "HF_HUB_CACHE"):
    value = os.environ.get(env_name)

    if value:
        roots.append(Path(value).expanduser())

unique_roots = []
seen = set()

for path in roots:
    normalized = str(path.absolute())

    if normalized not in seen:
        seen.add(normalized)
        unique_roots.append(path)

candidate_directories = set()
candidate_files = []

visited_files = 0
scan_truncated = False
existing_roots = []

for root in unique_roots:
    if not root.is_dir() or root.is_symlink():
        continue

    existing_roots.append(str(root))

    print("CHECKPOINT SEARCH ROOT:", root)

    for current_dir, dirs, files in os.walk(
        root,
        topdown=True,
        followlinks=False,
    ):
        current = Path(current_dir)

        depth = len(
            current.relative_to(root).parts
        )

        dirs[:] = sorted(
            name for name in dirs
            if depth < MAX_WALK_DEPTH
            and not (current / name).is_symlink()
        )

        files = sorted(files)

        directory_is_smolvla = (
            "smolvla" in str(current).lower()
            or "smol_vla" in str(current).lower()
        )

        # A local config containing the SmolVLA identifier
        # is a candidate only; no model is instantiated.
        config = current / "config.json"

        if (
            config.is_file()
            and not config.is_symlink()
            and config.stat().st_size <= 131072
        ):
            try:
                config_text = config.read_text(
                    encoding="utf-8"
                ).lower()

                if (
                    "smolvla" in config_text
                    or "smol_vla" in config_text
                ):
                    directory_is_smolvla = True
            except (UnicodeError, OSError):
                pass

        if directory_is_smolvla:
            candidate_directories.add(
                str(current)
            )

        for filename in files:
            visited_files += 1

            if visited_files > MAX_WALK_FILES:
                scan_truncated = True
                break

            path = current / filename

            if not filename.lower().endswith(
                WEIGHT_EXTENSIONS
            ):
                continue

            if not directory_is_smolvla:
                continue

            candidate_files.append({
                "path": str(path),
                "symlink": path.is_symlink(),
                "file_exists": path.is_file(),
            })

        if scan_truncated:
            break

    if scan_truncated:
        break

print("Checkpoint search roots inspected:", len(existing_roots))
print("File entries inspected:", visited_files)
print("Checkpoint scan truncated:", scan_truncated)

print(
    "SmolVLA candidate directories:",
    len(candidate_directories),
)

for path in sorted(candidate_directories)[:25]:
    print("CANDIDATE DIRECTORY:", path)

print(
    "Potential SmolVLA weight files:",
    len(candidate_files),
)

for item in candidate_files[:25]:
    print(
        "CANDIDATE WEIGHT:",
        item["path"],
        "| symlink:",
        item["symlink"],
        "| accessible:",
        item["file_exists"],
    )

if not candidate_directories:
    print(
        "No matching SmolVLA checkpoint directory "
        "was identified in the bounded search."
    )

print(
    "NOTE: this is not an exhaustive filesystem search. "
    "Candidate paths do not establish complete or "
    "compatible checkpoints."
)


section("9. RESEARCH INTERPRETATION")

successful_imports = [
    label
    for label, result in import_results.items()
    if result.get("success") is True
]

print(
    "Successful offline symbol imports:",
    len(successful_imports),
    "of",
    len(IMPORT_PROBES),
)

print("Local SmolVLA source availability: VERIFIED")
print("SmolVLA imports: INDIVIDUALLY TESTED")
print("SmolVLA checkpoint compatibility: UNVERIFIED")
print("Processor execution: NOT TESTED")
print("Complete observation schema: NOT YET VERIFIED")
print("Full SmolVLA inference: NOT EXECUTED")
print("Policy actions: NOT GENERATED")
print("Non-oracle reasoning generator: UNVERIFIED")
print("Live causal input availability: UNVERIFIED")
print("Runtime instruction authenticity: UNVERIFIED")
print("Oracle-free runtime data flow: UNVERIFIED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer created: NO")
print("Optimizer steps: ZERO")

print()
print(
    "The next step is to review the import outcomes, "
    "candidate checkpoint paths, and model input "
    "interfaces before authorizing any inference experiment."
)


section("10. VERIFY REPOSITORY REMAINS UNMODIFIED")

require(
    status() == {"?? " + SCRIPT},
    "Unexpected repository modifications: "
    + repr(sorted(status())),
)

require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "Git synchronization changed",
)

print("PASS: only Block 2 audit script remains untracked")
print("PASS: no research source modifications")
print("PASS: no dataset modifications")
print("PASS: no model checkpoint loading")
print("PASS: no policy forward pass")
print("PASS: no adapter injection")
print("PASS: no optimizer or training")

print("Block 2: AUDITED; EVIDENCE CLOSURE PENDING")

section("DAY 34 BLOCK 2 FEASIBILITY AUDIT COMPLETE")
