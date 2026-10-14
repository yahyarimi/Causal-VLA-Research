from pathlib import Path
import ast
import importlib.metadata
import importlib.util
import json
import re
import subprocess
import sys

PROJECT = Path.home() / "msc_thesis/project"

OUT_JSON = Path(
    "outputs/day22/01_native_smolvla_training_path_audit.json"
)

OUT_NOTE = Path(
    "notes/day22_block1_native_training_loss_audit.md"
)

EXPECTED_HEAD = "2dfc285"

MAX_FILE_BYTES = 2_000_000

EXCLUDED_PARTS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "outputs",
    "reports",
    "notes",
    "data",
}

SEARCH_PATTERNS = {
    "smolvla_identity": [
        r"\bSmolVLA\b",
        r"\bsmolvla\b",
        r"SmolVLAPolicy",
        r"SmolVLAConfig",
    ],

    "forward_definition": [
        r"def\s+forward\s*\(",
    ],

    "loss_terms": [
        r"\bloss\b",
        r"loss_dict",
        r"losses",
        r"compute_loss",
        r"loss_for",
        r"F\.",
        r"mse_loss",
        r"cross_entropy",
        r"l1_loss",
    ],

    "action_targets": [
        r"\baction\b",
        r"\bactions\b",
        r"action_target",
        r"action_targets",
        r"target_action",
        r"target_actions",
    ],

    "batch_inputs": [
        r"\bbatch\b",
        r"observation",
        r"image",
        r"state",
    ],

    "backward": [
        r"\.backward\s*\(",
        r"backward\s*\(",
    ],

    "optimizer": [
        r"optimizer\.step\s*\(",
        r"optimizer\.zero_grad\s*\(",
        r"optim\.",
    ],

    "policy_call": [
        r"policy\s*\(",
        r"model\s*\(",
        r"policy\.forward",
        r"model\.forward",
    ],
}

def req(cond, msg):
    if not cond:
        raise RuntimeError(msg)

def git(*args):
    return subprocess.check_output(
        ["git", *args]
    ).decode().strip()

def safe_read(path):
    try:
        if path.stat().st_size > MAX_FILE_BYTES:
            return None

        return path.read_text(
            encoding="utf-8",
            errors="replace",
        )
    except Exception:
        return None

def normalize_path(path):
    try:
        return str(path.resolve())
    except Exception:
        return str(path)

def iter_python_files(root):
    root = Path(root)

    if not root.exists():
        return

    for path in root.rglob("*.py"):
        if any(
            part in EXCLUDED_PARTS
            for part in path.parts
        ):
            continue

        yield path

def line_hits(path, text, patterns, max_hits=20):
    compiled = [
        re.compile(p, re.IGNORECASE)
        for p in patterns
    ]

    hits = []

    for lineno, line in enumerate(
        text.splitlines(),
        start=1,
    ):
        if any(rx.search(line) for rx in compiled):
            hits.append({
                "line":
                    lineno,
                "text":
                    line.strip()[:300],
            })

            if len(hits) >= max_hits:
                break

    return hits

def source_excerpt(text, center_line, radius=4):
    lines = text.splitlines()

    start = max(1, center_line - radius)
    end = min(len(lines), center_line + radius)

    return {
        "start_line":
            start,

        "end_line":
            end,

        "text":
            "\n".join(
                f"{i:05d}: {lines[i-1]}"
                for i in range(start, end + 1)
            ),
    }

def ast_summary(path, text):
    result = {
        "classes": [],
        "functions": [],
    }

    try:
        tree = ast.parse(text)
    except SyntaxError:
        return result

    for node in ast.walk(tree):
        if isinstance(
            node,
            (ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            result["functions"].append({
                "name":
                    node.name,
                "line":
                    node.lineno,
            })

        elif isinstance(node, ast.ClassDef):
            result["classes"].append({
                "name":
                    node.name,
                "line":
                    node.lineno,
            })

    return result

print("=" * 72)
print("DAY 22 BLOCK 1 — NATIVE SMOLVLA TRAINING-PATH & LOSS AUDIT")
print("=" * 72)

# ---------------------------------------------------------
# 1. Repository gate
# ---------------------------------------------------------

req(
    git("rev-parse", "--short", "HEAD") == EXPECTED_HEAD,
    "unexpected HEAD"
)

req(
    git("rev-parse", "--short", "origin/main") == EXPECTED_HEAD,
    "unexpected origin/main"
)

status = set(filter(
    None,
    git(
        "status",
        "--porcelain=v1",
        "--untracked-files=all"
    ).splitlines()
))

allowed = {
    "?? experiments/day22/01_audit_native_smolvla_training_path.py",
    "?? notes/day22_block1_native_training_loss_audit.md",
    "?? outputs/day22/01_native_smolvla_training_path_audit.json",
    "?? outputs/day22/01_native_smolvla_training_path_audit.txt",
}

req(
    status <= allowed,
    "unexpected working-tree changes: "
    + repr(sorted(status - allowed))
)

print("PASS: starting checkpoint 2dfc285")
print("PASS: no unexpected working-tree changes")

# ---------------------------------------------------------
# 2. Locate active LeRobot package if available
# ---------------------------------------------------------

package_info = {
    "lerobot_importable":
        False,

    "lerobot_version":
        None,

    "lerobot_spec_origin":
        None,

    "lerobot_package_roots":
        [],

    "python_executable":
        sys.executable,
}

roots = [PROJECT]

spec = importlib.util.find_spec("lerobot")

if spec is not None:
    package_info["lerobot_importable"] = True
    package_info["lerobot_spec_origin"] = spec.origin

    if spec.submodule_search_locations:
        for root in spec.submodule_search_locations:
            p = Path(root)

            package_info[
                "lerobot_package_roots"
            ].append(
                normalize_path(p)
            )

            roots.append(p)

    try:
        package_info["lerobot_version"] = (
            importlib.metadata.version("lerobot")
        )
    except Exception:
        package_info["lerobot_version"] = None

# Deduplicate physical roots.
deduped_roots = []

seen_roots = set()

for root in roots:
    resolved = normalize_path(root)

    if resolved not in seen_roots:
        deduped_roots.append(Path(resolved))
        seen_roots.add(resolved)

roots = deduped_roots

print(
    "PASS: Python executable = "
    + package_info["python_executable"]
)

if package_info["lerobot_importable"]:
    print("PASS: lerobot import is discoverable")

    if package_info["lerobot_version"]:
        print(
            "PASS: installed lerobot version = "
            + package_info["lerobot_version"]
        )
    else:
        print(
            "INFO: lerobot version metadata unavailable"
        )
else:
    print(
        "INFO: lerobot is not importable as an installed package; "
        "project-local source search will still run"
    )

# ---------------------------------------------------------
# 3. Scan source files
# ---------------------------------------------------------

all_files = {}

for root in roots:
    for path in iter_python_files(root):
        all_files[
            normalize_path(path)
        ] = path

print(
    f"PASS: {len(all_files)} Python source files available "
    "for static inspection"
)

source_records = []

for normalized, path in sorted(all_files.items()):
    text = safe_read(path)

    if text is None:
        continue

    lower = text.lower()
    filename_lower = path.name.lower()

    is_smolvla = (
        "smolvla" in filename_lower
        or "smolvla" in lower
        or "smolvla" in lower
    )

    is_training_candidate = (
        (
            "backward(" in lower
            or ".backward(" in lower
        )
        and (
            "optimizer.step" in lower
            or "optim.step" in lower
        )
    )

    is_policy_training_candidate = (
        is_training_candidate
        and (
            "policy" in lower
            or "model" in lower
        )
    )

    is_loss_candidate = (
        "loss" in lower
        and (
            "forward" in lower
            or "actions" in lower
            or "action" in lower
        )
    )

    if not (
        is_smolvla
        or is_training_candidate
        or is_loss_candidate
    ):
        continue

    record = {
        "path":
            normalized,

        "relative_to_project":
            None,

        "flags": {
            "smolvla_source":
                is_smolvla,

            "training_candidate":
                is_training_candidate,

            "policy_training_candidate":
                is_policy_training_candidate,

            "loss_candidate":
                is_loss_candidate,
        },

        "ast":
            ast_summary(path, text),

        "hits":
            {},
    }

    try:
        record["relative_to_project"] = str(
            path.resolve().relative_to(
                PROJECT.resolve()
            )
        )
    except Exception:
        pass

    for group, patterns in SEARCH_PATTERNS.items():
        hits = line_hits(
            path,
            text,
            patterns,
            max_hits=25,
        )

        if hits:
            record["hits"][group] = hits

    source_records.append(record)

smolvla_records = [
    x for x in source_records
    if x["flags"]["smolvla_source"]
]

training_records = [
    x for x in source_records
    if x["flags"]["training_candidate"]
]

policy_training_records = [
    x for x in source_records
    if x["flags"]["policy_training_candidate"]
]

loss_records = [
    x for x in source_records
    if x["flags"]["loss_candidate"]
]

req(
    len(smolvla_records) > 0,
    "no SmolVLA source files were discovered"
)

print(
    f"PASS: discovered {len(smolvla_records)} "
    "SmolVLA-related source files"
)

print(
    f"PASS: discovered {len(training_records)} "
    "files containing backward + optimizer-step logic"
)

print(
    f"PASS: discovered {len(policy_training_records)} "
    "policy/model training-loop candidates"
)

# ---------------------------------------------------------
# 4. Rank likely SmolVLA model/loss files
# ---------------------------------------------------------

def model_score(record):
    score = 0

    p = record["path"].lower()
    hit_keys = set(record["hits"].keys())

    if "modeling_smolvla" in p:
        score += 100

    if "smolvla" in p:
        score += 50

    if "forward_definition" in hit_keys:
        score += 20

    if "loss_terms" in hit_keys:
        score += 20

    if "action_targets" in hit_keys:
        score += 20

    if "configuration" in p:
        score -= 20

    return score

ranked_smolvla = sorted(
    smolvla_records,
    key=lambda x: (
        -model_score(x),
        x["path"],
    )
)

primary_model_record = ranked_smolvla[0]

primary_model_path = Path(
    primary_model_record["path"]
)

primary_model_text = safe_read(
    primary_model_path
)

req(
    primary_model_text is not None,
    "unable to read primary SmolVLA source"
)

print(
    "PASS: primary SmolVLA source candidate = "
    + str(primary_model_path)
)

# ---------------------------------------------------------
# 5. Identify likely native forward/loss lines
# ---------------------------------------------------------

primary_hits = {
    "forward":
        line_hits(
            primary_model_path,
            primary_model_text,
            [r"def\s+forward\s*\("],
            max_hits=20,
        ),

    "loss":
        line_hits(
            primary_model_path,
            primary_model_text,
            [
                r"\bloss\b",
                r"loss_dict",
                r"losses",
                r"mse_loss",
                r"cross_entropy",
                r"l1_loss",
                r"F\.",
            ],
            max_hits=40,
        ),

    "actions":
        line_hits(
            primary_model_path,
            primary_model_text,
            [
                r"\bactions\b",
                r"\baction\b",
            ],
            max_hits=40,
        ),
}

req(
    len(primary_hits["forward"]) > 0,
    "no forward() definition found in primary SmolVLA source"
)

req(
    len(primary_hits["loss"]) > 0,
    "no loss-related lines found in primary SmolVLA source"
)

req(
    len(primary_hits["actions"]) > 0,
    "no action-related lines found in primary SmolVLA source"
)

print("PASS: native SmolVLA forward() location discovered")
print("PASS: native SmolVLA loss-related source discovered")
print("PASS: native SmolVLA action-related source discovered")

# ---------------------------------------------------------
# 6. Capture bounded excerpts around important source lines
# ---------------------------------------------------------

excerpts = []

seen_excerpt_keys = set()

for category in [
    "forward",
    "loss",
    "actions",
]:
    for hit in primary_hits[category][:12]:
        key = (
            category,
            hit["line"],
        )

        if key in seen_excerpt_keys:
            continue

        seen_excerpt_keys.add(key)

        excerpts.append({
            "category":
                category,

            "path":
                normalize_path(
                    primary_model_path
                ),

            "center_line":
                hit["line"],

            "excerpt":
                source_excerpt(
                    primary_model_text,
                    hit["line"],
                    radius=5,
                ),
        })

# ---------------------------------------------------------
# 7. Locate likely training-loop file(s)
# ---------------------------------------------------------

def training_score(record):
    score = 0

    p = record["path"].lower()
    keys = set(record["hits"].keys())

    if "train" in Path(p).name:
        score += 20

    if "backward" in keys:
        score += 30

    if "optimizer" in keys:
        score += 30

    if "policy_call" in keys:
        score += 20

    if record["flags"]["policy_training_candidate"]:
        score += 30

    return score

ranked_training = sorted(
    training_records,
    key=lambda x: (
        -training_score(x),
        x["path"],
    )
)

training_excerpts = []

for record in ranked_training[:8]:
    path = Path(record["path"])
    text = safe_read(path)

    if text is None:
        continue

    for group, patterns in [
        (
            "policy_or_model_call",
            [
                r"policy\s*\(",
                r"model\s*\(",
                r"policy\.forward",
                r"model\.forward",
            ],
        ),
        (
            "backward",
            [
                r"\.backward\s*\(",
                r"backward\s*\(",
            ],
        ),
        (
            "optimizer_step",
            [
                r"optimizer\.step\s*\(",
                r"optim\.step\s*\(",
            ],
        ),
        (
            "loss_use",
            [
                r"\bloss\b",
            ],
        ),
    ]:
        hits = line_hits(
            path,
            text,
            patterns,
            max_hits=8,
        )

        for hit in hits[:4]:
            training_excerpts.append({
                "category":
                    group,

                "path":
                    normalize_path(path),

                "center_line":
                    hit["line"],

                "excerpt":
                    source_excerpt(
                        text,
                        hit["line"],
                        radius=5,
                    ),
            })

# ---------------------------------------------------------
# 8. Identify configuration source(s)
# ---------------------------------------------------------

config_records = []

for record in smolvla_records:
    p = Path(record["path"])

    if (
        "config" in p.name.lower()
        or "configuration" in p.name.lower()
    ):
        config_records.append(record)

# ---------------------------------------------------------
# 9. Static-only scientific boundaries
# ---------------------------------------------------------

scientific_boundaries = {
    "model_weights_loaded":
        False,

    "forward_pass_executed":
        False,

    "loss_numerically_computed":
        False,

    "backward_pass_executed":
        False,

    "optimizer_step_executed":
        False,

    "training_steps":
        0,

    "model_inferences":
        0,

    "simulator_actions":
        0,

    "future_observation_used_as_policy_input":
        False,

    "reasoning_loss_added":
        False,

    "smolvla_source_modified":
        False,
}

# ---------------------------------------------------------
# 10. Save machine-readable audit
# ---------------------------------------------------------

result = {
    "schema_version":
        "day22_block1_native_smolvla_training_path_audit_v1",

    "scheduled_research_date":
        "2026-10-07",

    "actual_catchup_execution_date":
        "2026-10-14",

    "starting_commit":
        EXPECTED_HEAD,

    "environment": {
        "python_executable":
            sys.executable,

        "package_info":
            package_info,

        "searched_roots":
            [
                normalize_path(x)
                for x in roots
            ],
    },

    "discovery_counts": {
        "python_files_scanned":
            len(all_files),

        "smolvla_related_files":
            len(smolvla_records),

        "training_loop_candidates":
            len(training_records),

        "policy_training_loop_candidates":
            len(policy_training_records),

        "loss_candidates":
            len(loss_records),
    },

    "primary_smolvla_source": {
        "path":
            normalize_path(
                primary_model_path
            ),

        "ast":
            primary_model_record["ast"],

        "forward_hits":
            primary_hits["forward"],

        "loss_hits":
            primary_hits["loss"],

        "action_hits":
            primary_hits["actions"],

        "bounded_excerpts":
            excerpts,
    },

    "smolvla_related_sources":
        ranked_smolvla,

    "training_loop_candidates":
        ranked_training,

    "training_loop_excerpts":
        training_excerpts,

    "configuration_candidates":
        config_records,

    "native_path_status": {
        "smolvla_source_located":
            True,

        "forward_definition_located":
            len(primary_hits["forward"]) > 0,

        "loss_related_source_located":
            len(primary_hits["loss"]) > 0,

        "action_related_source_located":
            len(primary_hits["actions"]) > 0,

        "training_loop_candidate_located":
            len(training_records) > 0,

        "exact_native_loss_semantics_verified":
            False,

        "exact_batch_to_loss_trace_verified":
            False,

        "reasoning_integration_point_verified":
            False,
    },

    "scientific_boundaries":
        scientific_boundaries,

    "gate_status_after_block1_discovery": {
        "G1_field_semantics":
            "verified",

        "G2_ground_truth_annotations":
            "verified",

        "G3_leakage_safe_splits":
            "verified",

        "G4_native_training_loss":
            "unverified",

        "G5_parameter_isolation":
            "unverified",

        "G6_controls_and_metrics":
            "unverified",

        "G7_compute_and_safety":
            "unverified",
    },

    "training_ready":
        False,
}

OUT_JSON.write_text(
    json.dumps(
        result,
        indent=2,
        sort_keys=True
    ) + "\n"
)

# ---------------------------------------------------------
# 11. Human-readable audit note
# ---------------------------------------------------------

model_path_text = normalize_path(
    primary_model_path
)

training_paths = [
    x["path"]
    for x in ranked_training[:8]
]

note_lines = [
    "# Day 22 Block 1 — Native SmolVLA Training/Loss Audit",
    "",
    "**Scheduled research date:** October 7, 2026.",
    "",
    "**Actual catch-up execution:** October 14, 2026.",
    "",
    "**Starting checkpoint:** `2dfc285`.",
    "",
    "## Purpose",
    "",
    "Locate the actual SmolVLA/LeRobot source used in the current",
    "environment before designing any reasoning-loss integration.",
    "",
    "This block is static/read-only source inspection.",
    "",
    "## Environment",
    "",
    f"- Python executable: `{sys.executable}`",
    f"- LeRobot importable: `{package_info['lerobot_importable']}`",
    f"- LeRobot version: `{package_info['lerobot_version']}`",
    "",
    "## Primary SmolVLA source candidate",
    "",
    f"`{model_path_text}`",
    "",
    "The source contains a forward definition, action-related code,",
    "and loss-related code requiring detailed semantic tracing before",
    "any modification is justified.",
    "",
    "## Training-loop candidates",
    "",
]

if training_paths:
    for p in training_paths:
        note_lines.append(f"- `{p}`")
else:
    note_lines.append(
        "- No backward/optimizer training-loop file was conclusively "
        "identified in this discovery pass."
    )

note_lines.extend([
    "",
    "## Scientific status",
    "",
    "This discovery pass does not yet establish the exact native loss",
    "semantics or the exact reasoning-supervision integration point.",
    "",
    "No model weights were loaded.",
    "",
    "No forward pass was executed.",
    "",
    "No loss was numerically computed.",
    "",
    "No backward pass or optimizer step occurred.",
    "",
    "No SmolVLA source was modified.",
    "",
    "## Gate status",
    "",
    "G1: VERIFIED.",
    "",
    "G2: VERIFIED.",
    "",
    "G3: VERIFIED.",
    "",
    "G4 Native Training Loss: UNVERIFIED.",
    "",
    "G5-G7: UNVERIFIED.",
    "",
    "Training readiness: FALSE.",
    "",
])

OUT_NOTE.write_text(
    "\n".join(note_lines).rstrip()
    + "\n"
)

# ---------------------------------------------------------
# 12. Console report
# ---------------------------------------------------------

print()
print("PRIMARY SMOLVLA SOURCE")
print(normalize_path(primary_model_path))

print()
print("FORWARD HITS")
for hit in primary_hits["forward"][:8]:
    print(
        f"  L{hit['line']}: "
        f"{hit['text']}"
    )

print()
print("LOSS-RELATED HITS")
for hit in primary_hits["loss"][:16]:
    print(
        f"  L{hit['line']}: "
        f"{hit['text']}"
    )

print()
print("ACTION-RELATED HITS")
for hit in primary_hits["actions"][:16]:
    print(
        f"  L{hit['line']}: "
        f"{hit['text']}"
    )

print()
print("TOP TRAINING-LOOP CANDIDATES")

if ranked_training:
    for record in ranked_training[:8]:
        print("  " + record["path"])
else:
    print("  NONE FOUND")

print()
print("PASS: static SmolVLA source audit completed")
print("PASS: no model weights loaded")
print("PASS: no model forward pass executed")
print("PASS: no numerical loss computation executed")
print("PASS: no backward pass executed")
print("PASS: no optimizer step executed")
print("PASS: no SmolVLA source modified")
print("PASS: G1 remains VERIFIED")
print("PASS: G2 remains VERIFIED")
print("PASS: G3 remains VERIFIED")
print("PASS: G4 remains UNVERIFIED")
print("PASS: G5-G7 remain UNVERIFIED")
print("PASS: training readiness remains FALSE")
print("PASS: zero inference/training/simulation")

print()
print("DAY 22 BLOCK 1 NATIVE SMOLVLA SOURCE DISCOVERY: PASS")
