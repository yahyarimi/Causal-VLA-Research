"""
Day 18 Block 1 — LIBERO demonstration-source provenance audit.

Scheduled research date: 2026-10-03
Actual catch-up execution: 2026-10-06

Read-only inspection of the local LIBERO checkout.
No network requests, downloads, installs, simulator
execution, model inference, or training.
"""

from pathlib import Path
import hashlib
import json
import re
import subprocess

ROOT = Path(__file__).resolve().parents[2]

PREFLIGHT = "outputs/day18/01_libero_demo_source_preflight.json"
AUDIT = "outputs/day18/02_libero_demo_source_audit.json"
REPORT = "reports/datasets/day18_libero_demo_source_audit.md"

LIBERO = Path.home() / "msc_thesis/third_party/LIBERO"

README = LIBERO / "README.md"
DOWNLOADER = (
    LIBERO
    / "benchmark_scripts"
    / "download_libero_datasets.py"
)

EXPECTED_HEAD = "c4f546d"

ALLOWED = {
    "experiments/day18/01_preflight_libero_demo_sources.py",
    "experiments/day18/02_generate_libero_source_audit.py",
    "outputs/day18/01_libero_demo_source_preflight.json",
    "outputs/day18/01_libero_demo_source_preflight.txt",
    AUDIT,
    REPORT,
    "outputs/day18/02_libero_demo_source_audit.txt",
}

SUITES = [
    "libero_spatial",
    "libero_object",
    "libero_goal",
    "libero_100",
]

def require(cond, msg):
    if not cond:
        raise RuntimeError(msg)

def git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=ROOT
    ).decode().strip()

def read(path):
    return Path(path).read_text(
        encoding="utf-8",
        errors="replace",
    )

def load(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8")
    )

def sha(path):
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()

def matching_lines(text, patterns):
    output = []

    for number, line in enumerate(
        text.splitlines(), 1
    ):
        labels = []

        for label, pattern in patterns.items():
            if re.search(
                pattern, line, re.IGNORECASE
            ):
                labels.append(label)

        if labels:
            output.append({
                "line": number,
                "text": line.strip()[:700],
                "matches": labels,
            })

    return output

print("=" * 76)
print("DAY 18 BLOCK 1 — LIBERO DEMO SOURCE PROVENANCE AUDIT")
print("=" * 76)

# --------------------------------------------------
# 1. Repository integrity.
# --------------------------------------------------

require(
    git("branch", "--show-current") == "main",
    "Unexpected branch",
)

require(
    git("rev-parse", "--short", "HEAD")
    == EXPECTED_HEAD,
    "Unexpected starting HEAD",
)

require(
    git("rev-parse", "--short", "origin/main")
    == EXPECTED_HEAD,
    "origin/main differs",
)

require(
    subprocess.run(
        ["git", "diff", "--quiet"],
        cwd=ROOT,
    ).returncode == 0,
    "Tracked thesis files changed",
)

require(
    subprocess.run(
        ["git", "diff", "--cached", "--quiet"],
        cwd=ROOT,
    ).returncode == 0,
    "Unexpected staged files",
)

untracked = set(filter(
    None,
    git(
        "ls-files",
        "--others",
        "--exclude-standard",
    ).splitlines(),
))

require(
    untracked <= ALLOWED,
    "Unexpected untracked files: "
    + repr(sorted(untracked - ALLOWED)),
)

print("PASS: correct Day 17 closure checkpoint")
print("PASS: Day 18 Block 1 files isolated")

# --------------------------------------------------
# 2. Verify preflight evidence.
# --------------------------------------------------

preflight = load(PREFLIGHT)

require(
    preflight["schema_version"]
    == "day18_block1_demo_source_preflight_v1",
    "Wrong preflight schema",
)

require(
    preflight["scheduled_research_date"]
    == "2026-10-03",
    "Wrong scheduled date",
)

require(
    preflight["actual_catchup_execution_date"]
    == "2026-10-06",
    "Wrong catch-up date",
)

require(
    preflight["starting_commit"] == EXPECTED_HEAD,
    "Wrong preflight starting commit",
)

scope = preflight["scope"]

for key in (
    "network_requests_performed",
    "downloads_performed",
    "packages_installed",
    "model_inference_executions",
    "training_steps",
    "simulator_actions",
):
    require(
        scope[key] == 0,
        "Unexpected activity: " + key,
    )

require(
    preflight[
        "expert_demonstration_files_locally_verified"
    ] is False,
    "Expert demonstrations unexpectedly verified",
)

require(
    preflight[
        "local_dataset_inventory"
    ]["files"] == 0,
    "Local dataset root no longer matches preflight",
)

print("PASS: preflight provenance verified")
print("PASS: local dataset root recorded empty")

# --------------------------------------------------
# 3. Verify LIBERO checkout.
# --------------------------------------------------

require(LIBERO.is_dir(), "LIBERO checkout missing")
require(README.is_file(), "LIBERO README missing")
require(
    DOWNLOADER.is_file(),
    "LIBERO downloader missing",
)

libero_head = subprocess.check_output(
    ["git", "-C", str(LIBERO), "rev-parse", "HEAD"]
).decode().strip()

libero_origin = subprocess.check_output(
    [
        "git", "-C", str(LIBERO),
        "remote", "get-url", "origin",
    ]
).decode().strip()

require(
    libero_head
    == "8f1084e3132a39270c3a13ebe37270a43ece2a01",
    "LIBERO checkout changed since preflight",
)

require(
    libero_origin
    == "https://github.com/Lifelong-Robot-Learning/LIBERO.git",
    "Unexpected LIBERO origin",
)

print("PASS: LIBERO checkout provenance")
print("LIBERO commit:", libero_head)

# --------------------------------------------------
# 4. Inspect exact local source evidence.
# --------------------------------------------------

readme = read(README)
downloader = read(DOWNLOADER)

patterns = {
    "human_teleoperation":
        r"human.{0,20}teleoperation|teleoperat",
    "huggingface":
        r"hugging.?face|huggingface",
    "download":
        r"download",
    "dataset":
        r"dataset",
    "license":
        r"CC BY 4\.0|Creative Commons|license",
    "hdf5":
        r"\.hdf5|hdf5",
    "libero_spatial":
        r"\blibero_spatial\b",
    "libero_object":
        r"\blibero_object\b",
    "libero_goal":
        r"\blibero_goal\b",
    "libero_100":
        r"\blibero_100\b",
}

readme_evidence = matching_lines(
    readme, patterns
)

downloader_evidence = matching_lines(
    downloader, patterns
)

suite_presence = {
    suite: {
        "in_readme": bool(
            re.search(
                rf"\b{re.escape(suite)}\b",
                readme,
                re.IGNORECASE,
            )
        ),
        "in_downloader": bool(
            re.search(
                rf"\b{re.escape(suite)}\b",
                downloader,
                re.IGNORECASE,
            )
        ),
    }
    for suite in SUITES
}

require(
    all(
        result["in_downloader"]
        for result in suite_presence.values()
    ),
    "Not all four expected suites appear in downloader",
)

# Extract source-code URL literals for audit only.
url_pattern = re.compile(
    r'https?://[^\s\'"<>]+'
)

urls = sorted(set(
    url_pattern.findall(readme)
    + url_pattern.findall(downloader)
))

# Extract argparse option strings.
argparse_options = sorted(set(
    re.findall(
        r'["\'](--[A-Za-z0-9_-]+)["\']',
        downloader,
    )
))

huggingface_evidence = bool(
    re.search(
        r"hugging.?face|huggingface",
        downloader,
        re.IGNORECASE,
    )
)

teleoperation_evidence = bool(
    re.search(
        r"human.{0,30}teleoperation|teleoperat",
        readme + "\n" + downloader,
        re.IGNORECASE,
    )
)

license_evidence = bool(
    re.search(
        r"CC BY 4\.0|Creative Commons",
        readme,
        re.IGNORECASE,
    )
)

hdf5_evidence = bool(
    re.search(
        r"\.hdf5|hdf5",
        readme + "\n" + downloader,
        re.IGNORECASE,
    )
)

print("PASS: four LIBERO suite names found in downloader")
print(
    "Human-teleoperation text evidence:",
    teleoperation_evidence,
)
print(
    "Hugging Face text evidence:",
    huggingface_evidence,
)
print(
    "Dataset-license text evidence:",
    license_evidence,
)
print(
    "HDF5 text evidence:",
    hdf5_evidence,
)

# --------------------------------------------------
# 5. Scientific interpretation.
# --------------------------------------------------

audit = {
    "schema_version":
        "day18_block1_libero_demo_source_audit_v1",

    "scheduled_research_date": "2026-10-03",
    "actual_catchup_execution_date": "2026-10-06",
    "starting_commit": EXPECTED_HEAD,

    "libero_repository": {
        "path": str(LIBERO),
        "origin": libero_origin,
        "commit": libero_head,
    },

    "source_files": {
        "readme": {
            "path": str(README),
            "sha256": sha(README),
        },
        "downloader": {
            "path": str(DOWNLOADER),
            "sha256": sha(DOWNLOADER),
        },
        "preflight": {
            "path": PREFLIGHT,
            "sha256": sha(PREFLIGHT),
        },
    },

    "suite_presence": suite_presence,

    "local_source_evidence": {
        "human_teleoperation_text_found":
            teleoperation_evidence,
        "huggingface_text_found":
            huggingface_evidence,
        "dataset_license_text_found":
            license_evidence,
        "hdf5_text_found":
            hdf5_evidence,
        "argparse_options":
            argparse_options,
        "url_literals":
            urls,
        "readme_matching_lines":
            readme_evidence,
        "downloader_matching_lines":
            downloader_evidence,
    },

    "local_dataset_state": {
        "configured_dataset_root":
            preflight[
                "configured_local_dataset_root"
            ],
        "file_count":
            preflight[
                "local_dataset_inventory"
            ]["files"],
        "demonstration_like_file_count":
            len(
                preflight[
                    "local_dataset_inventory"
                ]["data_files"]
            ),
    },

    "scientific_status": {
        "authoritative_local_libero_checkout_verified":
            True,
        "dataset_download_mechanism_locally_identified":
            True,
        "expert_demonstration_files_locally_verified":
            False,
        "expert_episode_structure_verified":
            False,
        "expert_action_semantics_verified":
            False,
        "real_reasoning_annotations_accepted":
            0,
        "real_episode_safe_splits_verified":
            False,
    },

    "activity_counts": {
        "network_requests": 0,
        "downloads": 0,
        "package_installs": 0,
        "model_inferences": 0,
        "adapter_training_steps": 0,
        "simulator_actions": 0,
    },

    "training_readiness_gates":
        preflight["training_readiness_gates"],
}

Path(AUDIT).parent.mkdir(
    parents=True,
    exist_ok=True,
)

Path(AUDIT).write_text(
    json.dumps(
        audit,
        indent=2,
        sort_keys=True,
    ) + "\n",
    encoding="utf-8",
)

report = f"""# Day 18 Block 1 — LIBERO Demonstration Source Audit

**Scheduled research date:** October 3, 2026.

**Actual catch-up execution:** October 6, 2026.

**Starting thesis checkpoint:** `{EXPECTED_HEAD}`.

## Local source provenance

LIBERO checkout:

- Origin: `{libero_origin}`
- Commit: `{libero_head}`
- README SHA-256: `{sha(README)}`
- Downloader SHA-256: `{sha(DOWNLOADER)}`

The local checkout contains
`benchmark_scripts/download_libero_datasets.py`.

All four expected suite identifiers occur in the
local downloader source:

- `libero_spatial`
- `libero_object`
- `libero_goal`
- `libero_100`

## Locally observed source evidence

Human-teleoperation wording found:
**{teleoperation_evidence}**

Hugging Face wording found:
**{huggingface_evidence}**

Dataset-license wording found:
**{license_evidence}**

HDF5 wording found:
**{hdf5_evidence}**

These statements describe text found in the pinned
local LIBERO checkout. They do not establish that
the corresponding demonstration files have already
been downloaded or inspected.

## Current local dataset state

Configured dataset directory:

`{preflight["configured_local_dataset_root"]}`

Files found there during the Day 18 preflight:
**{preflight["local_dataset_inventory"]["files"]}**

Demonstration-like files found there:
**{len(preflight["local_dataset_inventory"]["data_files"])}**

Therefore, genuine expert demonstration episodes
remain locally unverified.

## Scientific boundary

This block identifies the local LIBERO source
provenance and its demonstration acquisition
mechanism.

It does not yet verify:

- downloaded expert trajectories;
- trajectory observation/action structure;
- expert action semantics;
- real five-field reasoning annotations;
- leakage-safe real-data partitions;
- task success;
- reasoning-action faithfulness improvement.

G1–G7 remain unverified.

No network request, dataset download, package
installation, model inference, adapter training,
or simulator action occurred during this audit.

**Block 1 source audit status:** Generated;
independent verification pending.
"""

Path(REPORT).parent.mkdir(
    parents=True,
    exist_ok=True,
)

Path(REPORT).write_text(
    report,
    encoding="utf-8",
)

print()
print("Created:", AUDIT)
print("Created:", REPORT)
print()
print("PASS: authoritative local LIBERO checkout pinned")
print("PASS: official local downloader identified")
print("PASS: four suite identifiers verified in source")
print("PASS: no expert trajectories claimed")
print("PASS: zero downloads, installs, inference, training or simulation")
print("PASS: all seven readiness gates remain unverified")
print("DAY 18 BLOCK 1 SOURCE AUDIT: PASS")
