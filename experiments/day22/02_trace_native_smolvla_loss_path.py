from pathlib import Path
import ast
import json
import subprocess

MODEL = Path(
    "/home/abbayahayya/msc_thesis/third_party/lerobot/src/"
    "lerobot/policies/smolvla/modeling_smolvla.py"
)

TRAIN = Path(
    "/home/abbayahayya/msc_thesis/third_party/lerobot/src/"
    "lerobot/scripts/lerobot_train.py"
)

OUT_JSON = Path(
    "outputs/day22/02_native_smolvla_loss_trace.json"
)

OUT_TXT = Path(
    "outputs/day22/02_native_smolvla_loss_trace.txt"
)

NOTE = Path(
    "notes/day22_block1_native_loss_trace.md"
)

EXPECTED_HEAD = "2dfc285"

def req(cond, msg):
    if not cond:
        raise RuntimeError(msg)

def git(*args):
    return subprocess.check_output(
        ["git", *args]
    ).decode().strip()

def read_lines(path):
    return path.read_text().splitlines()

def numbered(lines, start, end):
    start = max(1, start)
    end = min(len(lines), end)

    rendered = []

    for i in range(start, end + 1):
        content = lines[i - 1]

        if content:
            rendered.append(
                f"{i:04d}: {content}"
            )
        else:
            rendered.append(
                f"{i:04d}:"
            )

    return "\n".join(rendered)

def parent_classes(tree):
    found = []

    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for child in node.body:
                if isinstance(
                    child,
                    (ast.FunctionDef, ast.AsyncFunctionDef)
                ):
                    found.append({
                        "class":
                            node.name,
                        "function":
                            child.name,
                        "lineno":
                            child.lineno,
                        "end_lineno":
                            getattr(
                                child,
                                "end_lineno",
                                child.lineno
                            ),
                    })

    return found

def function_defs(tree):
    rows = []

    for node in ast.walk(tree):
        if isinstance(
            node,
            (ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            rows.append({
                "name":
                    node.name,
                "lineno":
                    node.lineno,
                "end_lineno":
                    getattr(
                        node,
                        "end_lineno",
                        node.lineno
                    ),
            })

    return rows

def hits(lines, terms):
    out = []

    for i, line in enumerate(lines, start=1):
        low = line.lower()

        if any(term.lower() in low for term in terms):
            out.append({
                "lineno":
                    i,
                "text":
                    line.strip(),
            })

    return out

print("=" * 72)
print("DAY 22 BLOCK 1 — EXACT NATIVE SMOLVLA LOSS TRACE")
print("=" * 72)

# ---------------------------------------------------------
# 1. Repository and source gate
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
    "?? experiments/day22/02_trace_native_smolvla_loss_path.py",
    "?? notes/day22_block1_native_training_loss_audit.md",
    "?? notes/day22_block1_native_loss_trace.md",
    "?? outputs/day22/01_native_smolvla_training_path_audit.json",
    "?? outputs/day22/01_native_smolvla_training_path_audit.txt",
    "?? outputs/day22/02_native_smolvla_loss_trace.json",
    "?? outputs/day22/02_native_smolvla_loss_trace.txt",
}

req(
    status <= allowed,
    "unexpected working-tree changes: "
    + repr(sorted(status - allowed))
)

req(MODEL.exists(), "modeling_smolvla.py missing")
req(TRAIN.exists(), "lerobot_train.py missing")

model_lines = read_lines(MODEL)
train_lines = read_lines(TRAIN)

model_tree = ast.parse(MODEL.read_text())
train_tree = ast.parse(TRAIN.read_text())

print("PASS: repository checkpoint verified")
print("PASS: modeling_smolvla.py available")
print("PASS: lerobot_train.py available")

# ---------------------------------------------------------
# 2. Resolve forward() ownership exactly
# ---------------------------------------------------------

methods = parent_classes(model_tree)

forward_methods = [
    x for x in methods
    if x["function"] == "forward"
]

req(
    len(forward_methods) >= 2,
    "expected at least two class forward methods"
)

print()
print("FORWARD METHOD OWNERSHIP")

for row in sorted(
    forward_methods,
    key=lambda x: x["lineno"]
):
    print(
        f"  {row['class']}.forward "
        f"L{row['lineno']}-L{row['end_lineno']}"
    )

# Identify forward nearest previous audit hits.
forward_277 = min(
    forward_methods,
    key=lambda x: abs(x["lineno"] - 277)
)

forward_689 = min(
    forward_methods,
    key=lambda x: abs(x["lineno"] - 689)
)

req(
    abs(forward_277["lineno"] - 277) <= 5,
    "could not resolve forward near L277"
)

req(
    abs(forward_689["lineno"] - 689) <= 5,
    "could not resolve forward near L689"
)

print()
print(
    "PASS: wrapper/model forward near L277 belongs to "
    f"{forward_277['class']}"
)

print(
    "PASS: native lower-level forward near L689 belongs to "
    f"{forward_689['class']}"
)

# ---------------------------------------------------------
# 3. Capture complete forward bodies
# ---------------------------------------------------------

wrapper_excerpt = numbered(
    model_lines,
    forward_277["lineno"],
    forward_277["end_lineno"],
)

native_excerpt = numbered(
    model_lines,
    forward_689["lineno"],
    forward_689["end_lineno"],
)

print()
print("=" * 72)
print(
    f"{forward_277['class']}.forward "
    f"L{forward_277['lineno']}-L{forward_277['end_lineno']}"
)
print("=" * 72)
print(wrapper_excerpt)

print()
print("=" * 72)
print(
    f"{forward_689['class']}.forward "
    f"L{forward_689['lineno']}-L{forward_689['end_lineno']}"
)
print("=" * 72)
print(native_excerpt)

# ---------------------------------------------------------
# 4. Loss-signature search inside model source
# ---------------------------------------------------------

loss_terms = [
    "loss",
    "mse_loss",
    "l1_loss",
    "smooth_l1",
    "criterion",
    "noise",
    "velocity",
    "flow",
    "actions",
    "action_is_pad",
    "torch.mean",
    ".mean(",
    "reduction",
]

model_loss_hits = hits(
    model_lines,
    loss_terms,
)

req(
    any(
        "loss" in x["text"].lower()
        for x in model_loss_hits
    ),
    "no loss-related source found"
)

print()
print("=" * 72)
print("MODEL LOSS / TARGET / MASK HITS")
print("=" * 72)

for h in model_loss_hits:
    if (
        forward_689["lineno"] - 40
        <= h["lineno"]
        <= forward_689["end_lineno"] + 40
    ):
        print(
            f"  L{h['lineno']}: {h['text']}"
        )

# ---------------------------------------------------------
# 5. Search for exact return statements in both forwards
# ---------------------------------------------------------

def return_lines(
    lines,
    start,
    end
):
    result = []

    for i in range(start, end + 1):
        text = lines[i - 1].strip()

        if text.startswith("return "):
            result.append({
                "lineno":
                    i,
                "text":
                    text,
            })

    return result

wrapper_returns = return_lines(
    model_lines,
    forward_277["lineno"],
    forward_277["end_lineno"],
)

native_returns = return_lines(
    model_lines,
    forward_689["lineno"],
    forward_689["end_lineno"],
)

req(
    wrapper_returns,
    "wrapper forward has no return"
)

req(
    native_returns,
    "native forward has no return"
)

print()
print("WRAPPER FORWARD RETURNS")
for x in wrapper_returns:
    print(
        f"  L{x['lineno']}: {x['text']}"
    )

print()
print("NATIVE FORWARD RETURNS")
for x in native_returns:
    print(
        f"  L{x['lineno']}: {x['text']}"
    )

# ---------------------------------------------------------
# 6. Training loop: find policy call / backward / optimizer
# ---------------------------------------------------------

train_terms = [
    "policy(",
    "policy.forward",
    "loss",
    "backward(",
    "optimizer.step",
    "optimizer.zero_grad",
    "grad_norm",
    "accelerator.backward",
]

train_hits = hits(
    train_lines,
    train_terms,
)

req(
    any(
        "backward(" in x["text"]
        for x in train_hits
    ),
    "no backward call found"
)

req(
    any(
        "optimizer.step" in x["text"]
        for x in train_hits
    ),
    "no optimizer.step found"
)

print()
print("=" * 72)
print("TRAINING LOOP LOSS / BACKWARD / OPTIMIZER HITS")
print("=" * 72)

for h in train_hits:
    print(
        f"  L{h['lineno']}: {h['text']}"
    )

# ---------------------------------------------------------
# 7. Capture surrounding training-loop functions
# ---------------------------------------------------------

train_functions = function_defs(
    train_tree
)

relevant_function_rows = []

for fn in train_functions:
    body = "\n".join(
        train_lines[
            fn["lineno"] - 1:
            fn["end_lineno"]
        ]
    ).lower()

    if (
        "backward(" in body
        and "optimizer.step" in body
    ):
        relevant_function_rows.append(fn)

req(
    relevant_function_rows,
    "could not resolve training function containing backward + optimizer.step"
)

print()
print("=" * 72)
print("TRAINING FUNCTIONS CONTAINING BACKWARD + OPTIMIZER.STEP")
print("=" * 72)

training_function_excerpts = []

for fn in relevant_function_rows:
    excerpt = numbered(
        train_lines,
        fn["lineno"],
        fn["end_lineno"],
    )

    training_function_excerpts.append({
        **fn,
        "excerpt":
            excerpt,
    })

    print()
    print(
        f"{fn['name']} "
        f"L{fn['lineno']}-L{fn['end_lineno']}"
    )
    print(excerpt)

# ---------------------------------------------------------
# 8. Static extraction of batch/action/loss symbols
# ---------------------------------------------------------

native_text = "\n".join(
    model_lines[
        forward_689["lineno"] - 1:
        forward_689["end_lineno"]
    ]
)

wrapper_text = "\n".join(
    model_lines[
        forward_277["lineno"] - 1:
        forward_277["end_lineno"]
    ]
)

symbol_checks = {
    "wrapper_mentions_action":
        "action" in wrapper_text.lower(),

    "wrapper_mentions_loss":
        "loss" in wrapper_text.lower(),

    "native_mentions_action":
        "action" in native_text.lower(),

    "native_mentions_loss":
        "loss" in native_text.lower(),

    "native_mentions_noise":
        "noise" in native_text.lower(),

    "native_mentions_time":
        "time" in native_text.lower()
        or "timestep" in native_text.lower(),

    "native_mentions_mask":
        "mask" in native_text.lower()
        or "pad" in native_text.lower(),
}

print()
print("=" * 72)
print("STATIC SYMBOL CHECKS")
print("=" * 72)

for key, value in symbol_checks.items():
    print(
        f"  {key}: {value}"
    )

# ---------------------------------------------------------
# 9. Save structured audit artifact
# ---------------------------------------------------------

result = {
    "schema_version":
        "day22_block1_native_smolvla_loss_trace_v1",

    "scheduled_research_date":
        "2026-10-07",

    "actual_catchup_execution_date":
        "2026-10-14",

    "starting_commit":
        EXPECTED_HEAD,

    "environment": {
        "model_source":
            str(MODEL),

        "training_source":
            str(TRAIN),
    },

    "forward_methods":
        sorted(
            forward_methods,
            key=lambda x: x["lineno"]
        ),

    "resolved_forward_roles": {
        "forward_near_277":
            forward_277,

        "forward_near_689":
            forward_689,
    },

    "wrapper_forward_excerpt":
        wrapper_excerpt,

    "native_forward_excerpt":
        native_excerpt,

    "wrapper_return_statements":
        wrapper_returns,

    "native_return_statements":
        native_returns,

    "model_loss_related_hits":
        model_loss_hits,

    "training_loop_hits":
        train_hits,

    "training_functions_with_backward_and_step":
        training_function_excerpts,

    "static_symbol_checks":
        symbol_checks,

    "activity": {
        "model_weights_loaded":
            False,

        "model_forward_executed":
            False,

        "loss_numerically_computed":
            False,

        "backward_executed":
            False,

        "optimizer_step_executed":
            False,

        "source_modified":
            False,
    },

    "gate_status_after_trace": {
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

NOTE.write_text(
f"""# Day 22 Block 1 — Native SmolVLA Loss Trace

**Scheduled research date:** October 7, 2026.

**Actual catch-up execution:** October 14, 2026.

**Starting checkpoint:** `2dfc285`.

## Purpose

Trace the exact native SmolVLA training-loss pathway from source code
before designing any five-field reasoning supervision integration.

## Sources

Primary SmolVLA model source:

`{MODEL}`

Training-loop source:

`{TRAIN}`

## Forward ownership

Forward near the previously discovered line 277:

`{forward_277['class']}.forward`

Forward near the previously discovered line 689:

`{forward_689['class']}.forward`

The complete bodies and return statements are preserved in:

`outputs/day22/02_native_smolvla_loss_trace.json`

and

`outputs/day22/02_native_smolvla_loss_trace.txt`

## Scientific state

This block performs static source inspection only.

No weights were loaded.

No forward pass was executed.

No numerical loss was computed.

No backward pass occurred.

No optimizer step occurred.

No SmolVLA source was modified.

G1-G3 remain VERIFIED.

G4 remains UNVERIFIED.

G5-G7 remain UNVERIFIED.

Training readiness remains FALSE.
""".rstrip() + "\n"
)

print()
print("PASS: exact forward ownership resolved")
print("PASS: complete wrapper forward captured")
print("PASS: complete native forward captured")
print("PASS: forward return statements captured")
print("PASS: model loss/target/mask source hits captured")
print("PASS: training loss/backward/optimizer path captured")
print("PASS: no model weights loaded")
print("PASS: no forward pass executed")
print("PASS: no numerical loss computed")
print("PASS: no backward pass executed")
print("PASS: no optimizer step executed")
print("PASS: no source modified")
print("PASS: G1-G3 remain VERIFIED")
print("PASS: G4 remains UNVERIFIED")
print("PASS: G5-G7 remain UNVERIFIED")
print("PASS: training readiness remains FALSE")
print()
print("DAY 22 BLOCK 1 EXACT NATIVE LOSS TRACE: PASS")
