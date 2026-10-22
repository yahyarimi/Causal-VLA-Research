"""Day 35 Block 2: diagnose missing offline tokenizer assets.

Search bounded local cache/model directories and inspect the
installed LeRobot tokenizer processor source. No downloads,
model construction, checkpoint loading or policy execution.
"""

from pathlib import Path
from datetime import datetime
import ast
import json
import os
import subprocess

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = "experiments/day35/02b_audit_tokenizer_assets.py"
OUTPUT = "outputs/day35/02b_tokenizer_assets.json"
BASELINE = "5a84bcf"

ASSET_NAMES = {
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "tokenizer.model",
    "sentencepiece.bpe.model",
    "added_tokens.json",
    "chat_template.jinja",
}

MAX_ENTRIES = 20000
MAX_DEPTH = 8


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=ROOT, text=True
    ).strip()


def status():
    return set(
        subprocess.check_output(
            [
                "git", "status", "--porcelain",
                "--untracked-files=all",
            ],
            cwd=ROOT, text=True
        ).splitlines()
    )


def section(title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


section("DAY 35 BLOCK 2 — OFFLINE TOKENIZER ASSET AUDIT")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Block 1 commit",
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

expected_initial = {
    "?? experiments/day35/02_test_processor_inputs.py",
    "?? outputs/day35/02_processor_input_diagnostics.json",
    "?? " + SCRIPT,
}

require(
    status() == expected_initial,
    "Unexpected working-tree changes: "
    + repr(sorted(status())),
)

require(
    not (ROOT / OUTPUT).exists(),
    "Refusing to overwrite existing evidence",
)

ast.parse(
    (ROOT / SCRIPT).read_text(encoding="utf-8")
)

prior = json.loads(
    (
        ROOT /
        "outputs/day35/02_processor_input_diagnostics.json"
    ).read_text(encoding="utf-8")
)

results = prior["results"]

require(
    results["config"]["status"] == "PASS",
    "Configuration loading was not successful",
)
require(
    results["libero_observation"]["status"] == "PASS",
    "Real LIBERO observation was not verified",
)
require(
    results["tokenizer"]["status"] == "FAILED",
    "Expected tokenizer failure not recorded",
)
require(
    results["processor_factory"]["status"] == "FAILED",
    "Expected processor factory failure not recorded",
)
require(
    results["processor_execution"]["status"] == "NOT_TESTED",
    "Unexpected processor execution status",
)

print("PASS: Git baseline and research evidence verified")
print("PASS: local policy configuration loads")
print("PASS: real LIBERO observation is available")
print("CONFIRMED BLOCKER: offline tokenizer loading failed")


section("1. IDENTIFY EXACT REQUIRED LANGUAGE MODEL")

config_path = (
    Path(prior["checkpoint_directory"]) /
    "config.json"
)

config = json.loads(
    config_path.read_text(encoding="utf-8")
)

model_id = config["vlm_model_name"]
expected_model = "HuggingFaceTB/SmolVLM2-500M-Instruct"

require(
    model_id == expected_model,
    "Tokenizer model identifier changed",
)

print("Tokenizer model:", model_id)

cache_name = "models--" + model_id.replace("/", "--")

print("Expected Hugging Face cache name:", cache_name)
print("Tokenizer maximum length:", config["tokenizer_max_length"])


section("2. SEARCH LOCAL CACHE AND THESIS MODEL DIRECTORIES")

home = Path.home()
thesis = ROOT.parent

roots = [
    thesis / "checkpoints",
    thesis / "models",
    thesis / "third_party",
    home / ".cache" / "huggingface",
    home / ".cache" / "torch",
]

for variable in (
    "HF_HOME",
    "HF_HUB_CACHE",
    "TRANSFORMERS_CACHE",
):
    value = os.environ.get(variable)
    if value:
        roots.append(Path(value).expanduser())

roots = list(dict.fromkeys(
    str(p.absolute()) for p in roots
))

candidate_dirs = {}
visited_entries = 0
truncated = False
existing_roots = []

for root_text in roots:
    root = Path(root_text)

    if not root.is_dir() or root.is_symlink():
        continue

    existing_roots.append(str(root))
    print("SEARCH ROOT:", root)

    for current, dirs, files in os.walk(
        root, topdown=True, followlinks=False
    ):
        directory = Path(current)
        depth = len(directory.relative_to(root).parts)

        dirs[:] = sorted(
            name for name in dirs
            if depth < MAX_DEPTH
            and name not in {
                ".git", "__pycache__", ".pytest_cache",
                "node_modules", ".venv"
            }
            and not (directory / name).is_symlink()
        )

        visited_entries += len(dirs) + len(files)

        if visited_entries > MAX_ENTRIES:
            truncated = True
            break

        found = sorted(set(files) & ASSET_NAMES)

        if found:
            candidate_dirs[str(directory)] = found

    if truncated:
        break

print("\nDirectories containing tokenizer-related files:",
      len(candidate_dirs))
print("Entries inspected:", visited_entries)
print("Scan truncated:", truncated)

for directory, names in sorted(candidate_dirs.items())[:40]:
    print("\nCANDIDATE:", directory)
    print("  Files:", ", ".join(names))
    print(
        "  Relevant model path:",
        (
            cache_name.lower() in directory.lower()
            or "smolvlm2" in directory.lower()
        ),
    )

if len(candidate_dirs) > 40:
    print("Additional directories:", len(candidate_dirs) - 40)

expected_cache_roots = [
    home / ".cache" / "huggingface" / "hub" / cache_name
]

for variable in ("HF_HUB_CACHE",):
    value = os.environ.get(variable)
    if value:
        expected_cache_roots.append(
            Path(value).expanduser() / cache_name
        )

for path in expected_cache_roots:
    print(
        "EXACT MODEL CACHE:",
        path,
        "| exists:",
        path.is_dir(),
    )


section("3. INSPECT INSTALLED TOKENIZER PROCESSOR SOURCE")

source_root = Path(
    json.loads(
        (
            ROOT /
            "outputs/day34/01_smolvla_installation_audit.json"
        ).read_text(encoding="utf-8")
    )["lerobot_source_root"]
)

processor_root = source_root / "processor"
source_findings = []

for path in sorted(processor_root.glob("*.py")):
    if path.is_symlink() or path.stat().st_size > 200000:
        continue

    text = path.read_text(encoding="utf-8")

    if "TokenizerProcessorStep" not in text:
        continue

    tree = ast.parse(text)

    classes = [
        node for node in tree.body
        if isinstance(node, ast.ClassDef)
        and node.name == "TokenizerProcessorStep"
    ]

    calls = []

    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "from_pretrained"
        ):
            calls.append(node.lineno)

    finding = {
        "file": str(path),
        "defines_tokenizer_step": bool(classes),
        "from_pretrained_call_lines": calls[:20],
    }
    source_findings.append(finding)

    print("SOURCE:", path.name)
    print("  Defines tokenizer step:", bool(classes))
    print("  from_pretrained call lines:", calls[:20])

print(
    "NOTE: source inspection does not run or "
    "instantiate the tokenizer processor."
)


section("4. SAVE DIAGNOSTIC EVIDENCE")

report = {
    "research_day": 35,
    "block": 2,
    "substep": "offline_tokenizer_asset_discovery",
    "recorded_at": datetime.now().astimezone().isoformat(),
    "baseline_commit": BASELINE,
    "status": "OFFLINE_TOKENIZER_ASSET_AUDIT_COMPLETED",
    "expected_model_id": model_id,
    "cache_directory_name": cache_name,
    "roots_inspected": existing_roots,
    "entries_inspected": visited_entries,
    "scan_truncated": truncated,
    "candidate_asset_directories": candidate_dirs,
    "tokenizer_processor_source_findings": source_findings,
    "tokenizer_import_verified": False,
    "processor_construction_verified": False,
    "processor_execution_verified": False,
    "checkpoint_loaded": False,
    "policy_inference_executed": False,
    "policy_actions_generated": False,
    "non_oracle_reasoning_generator_verified": False,
    "runtime_instruction_authenticated": False,
    "adapter_conditioning_authorized": False,
    "optimizer_steps": 0,
    "training_readiness": False,
    "training_performed": False,
    "gates": {
        "G5": "UNVERIFIED",
        "G6": "UNVERIFIED",
        "G7": "UNVERIFIED",
    },
}

output = ROOT / OUTPUT

with output.open("x", encoding="utf-8") as stream:
    json.dump(report, stream, indent=2)
    stream.write("\n")

require(
    status() == expected_initial | {"?? " + OUTPUT},
    "Unexpected repository modifications",
)

print("PASS: local tokenizer asset audit saved")
print("PASS: existing Block 2 evidence preserved")
print("PASS: no network or model downloads")
print("PASS: no checkpoint or policy execution")
print("PASS: adapter conditioning remains DENIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")
print("PASS: optimizer steps remain ZERO")

section("DAY 35 BLOCK 2 TOKENIZER AUDIT COMPLETE")
