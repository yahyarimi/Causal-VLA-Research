"""Day 37 Block 1 research closure.

Verify tokenizer, normalization, and typed postprocessor
evidence. Write a research note and commit/push only the
six intended artifacts.

No model loading, inference, robot execution, or training.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
import ast
import json
import subprocess

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "9a65a1b"

AUDIT_SCRIPT = "experiments/day37/01_audit_tokenizer_normalization.py"
PROBE_SCRIPT = "experiments/day37/01b_test_typed_postprocessor.py"
CLOSE_SCRIPT = "experiments/day37/01_close_tokenizer_normalization.py"

AUDIT_JSON = "outputs/day37/01_tokenizer_normalization_audit.json"
PROBE_JSON = "outputs/day37/01b_typed_postprocessor.json"

NOTE = "notes/day37_block1_tokenizer_normalization.md"

ARTIFACTS = {
    AUDIT_SCRIPT,
    PROBE_SCRIPT,
    CLOSE_SCRIPT,
    AUDIT_JSON,
    PROBE_JSON,
    NOTE,
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=ROOT, text=True
    ).strip()


def run_git(*args):
    subprocess.run(
        ["git", *args], cwd=ROOT, check=True
    )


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


def read_json(relative):
    path = ROOT / relative

    require(
        path.is_file() and not path.is_symlink(),
        "Missing research evidence: " + relative
    )

    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    h = sha256()

    with path.open("rb") as stream:
        for part in iter(
            lambda: stream.read(1048576), b""
        ):
            h.update(part)

    return h.hexdigest()


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


section("DAY 37 BLOCK 1 — RESEARCH EVIDENCE CLOSURE")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Day 36 closing commit"
)
require(
    git("branch", "--show-current") == "main",
    "Expected main branch"
)
require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "Repository not synchronized"
)
require(
    git("config", "user.email") == "yahyarimi01@gmail.com",
    "Unexpected Git author"
)
require(
    not git("diff", "--cached", "--name-only"),
    "Unexpected staged files"
)

require(
    status() == {
        "?? " + name for name in ARTIFACTS - {NOTE}
    },
    "Unexpected working-tree modifications: "
    + repr(sorted(status()))
)

require(
    not (ROOT / NOTE).exists(),
    "Refusing to overwrite existing research note"
)

for relative in (
    AUDIT_SCRIPT,
    PROBE_SCRIPT,
    CLOSE_SCRIPT,
):
    ast.parse(
        (ROOT / relative).read_text(encoding="utf-8")
    )

print("PASS: Day 36 closing commit verified")
print("PASS: repository synchronized")
print("PASS: Git author verified")
print("PASS: three experimental/closure scripts parse")
print("PASS: exactly five initial untracked artifacts")


section("1. VERIFY DAY 36 INFERENCE BASELINE")

baseline = read_json(
    "outputs/day36/04_final_gate_review.json"
)

require(
    baseline["status"] == "DAY36_EVIDENCE_REVIEW_PASSED",
    "Day 36 scientific evidence incomplete"
)
require(
    baseline["completed_blocks"] == [1, 2, 3, 4],
    "Day 36 research not fully closed"
)
require(
    baseline["actual_unconditioned_cpu_inference_verified"] is True,
    "Previous genuine policy inference unverified"
)
require(
    baseline["action_tensor_shape"] == [1, 50, 7],
    "Unexpected previous action shape"
)
require(
    baseline["dataset_normalization_stats_supplied"] is False,
    "Previous normalization status changed"
)

print("PASS: actual Day 36 inference verified")
print("PASS: pretrained action chunk shape [1,50,7]")
print("PASS: previous inference lacked dataset statistics")


section("2. VERIFY INITIAL TOKENIZER/NORMALIZATION AUDIT")

audit = read_json(AUDIT_JSON)

require(
    audit["research_day"] == 37 and audit["block"] == 1,
    "Incorrect audit identity"
)
require(
    audit["baseline_commit"] == BASELINE,
    "Incorrect audit baseline"
)
require(
    audit["status"] ==
    "TOKENIZER_NORMALIZATION_DIAGNOSTIC_COMPLETED",
    "Initial audit incomplete"
)

assets = audit["tokenizer_asset_fingerprints"]

for filename in (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
):
    require(
        assets[filename]["present"] is True,
        "Missing local tokenizer asset: " + filename
    )

    path = (
        ROOT.parent /
        "checkpoints/smolvlm_backbone_assets" /
        filename
    )

    require(
        digest(path) == assets[filename]["sha256"],
        "Tokenizer asset changed: " + filename
    )

require(
    audit["original_vlm_identifier"] ==
    "HuggingFaceTB/SmolVLM2-500M-Instruct",
    "Unexpected original model identifier"
)

initial_dynamic = audit["dynamic_processor_diagnostic"]

require(
    initial_dynamic["status"] ==
    "OFFLINE_PROCESSOR_SEMANTICS_AUDIT_COMPLETED",
    "Initial processor audit did not complete"
)
require(
    initial_dynamic["tokenizer_loaded"] is True,
    "Tokenizer loading did not pass"
)
require(
    initial_dynamic["processor_factory_constructed"] is True,
    "Processor construction did not pass"
)
require(
    initial_dynamic["tokenizer_vocab_size"] == 49280,
    "Unexpected tokenizer vocabulary"
)
require(
    initial_dynamic["postprocessor_probe_succeeded"] is False,
    "Original input-type failure not preserved"
)
require(
    "PolicyAction" in initial_dynamic[
        "postprocessor_probe_error"
    ],
    "Expected input-type failure absent"
)

mapping = initial_dynamic["normalization_mapping_repr"]

require(
    "MEAN_STD" in mapping and "IDENTITY" in mapping,
    "Normalization mapping evidence incomplete"
)

print("PASS: local tokenizer asset fingerprints")
print("PASS: local tokenizer vocabulary of 49,280")
print("PASS: VISUAL identity normalization configured")
print("PASS: STATE and ACTION mean/std normalization configured")
print("PASS: original dictionary-input error preserved")


section("3. VERIFY CORRECTED TYPED POSTPROCESSOR")

probe = read_json(PROBE_JSON)

require(
    probe["research_day"] == 37
    and probe["block"] == 1
    and probe["substep"] == "typed_postprocessor_probe",
    "Incorrect typed-probe identity"
)
require(
    probe["baseline_commit"] == BASELINE,
    "Incorrect typed-probe baseline"
)
require(
    probe["status"] ==
    "TYPED_POSTPROCESSOR_PROBE_RECORDED",
    "Typed probe not recorded"
)

result = probe["runtime_result"]

require(
    result["status"] ==
    "TYPED_POSTPROCESSOR_DIAGNOSTIC_COMPLETED",
    "Typed postprocessor diagnostic incomplete"
)
require(
    result["policy_action_is_tensor_alias"] is True,
    "PolicyAction is not the expected tensor alias"
)

require(
    result["postprocessor_steps"] == [
        "UnnormalizerProcessorStep",
        "DeviceProcessorStep",
    ],
    "Unexpected postprocessor stage inventory"
)

no_stats = result["no_stats_typed_probe"]

require(
    no_stats["status"] == "PASS",
    "No-statistics test did not pass"
)
require(
    no_stats["output"]["shape"] == [1, 50, 7],
    "Unexpected no-statistics output shape"
)
require(
    no_stats["output"]["finite"] is True,
    "Nonfinite no-statistics output"
)
require(
    no_stats["unchanged"] is True,
    "No-statistics output was not identical"
)
require(
    no_stats["max_abs_difference"] == 0.0,
    "No-statistics output difference nonzero"
)

print("PASS: installed PolicyAction is torch.Tensor")
print("PASS: two postprocessor stages verified")
print("PASS: correctly typed no-statistics probe")
print("PASS: no-statistics output unchanged in tested case")
print("PASS: maximum absolute difference = 0.0")


section("4. VERIFY ARTIFICIAL-STATISTICS TRANSFORMATION")

synthetic = result["synthetic_stats_probe"]

require(
    synthetic["status"] == "PASS",
    "Artificial-statistics test did not pass"
)
require(
    synthetic["not_checkpoint_training_statistics"] is True,
    "Artificial stats not clearly identified"
)
require(
    synthetic["formula_agrees_within_1e_5"] is True,
    "Synthetic unnormalization formula did not agree"
)
require(
    synthetic["max_abs_deviation_from_formula"] == 0.0,
    "Unexpected formula deviation"
)
require(
    synthetic["artificial_mean"] ==
    [1., 2., 3., 4., 5., 6., 7.],
    "Unexpected synthetic means"
)
require(
    synthetic["artificial_std"] == [2.] * 7,
    "Unexpected synthetic standard deviations"
)

print("PASS: typed artificial-statistics probe")
print("PASS: action × artificial_std + artificial_mean")
print("PASS: zero observed formula deviation")
print("NOTE: these values are NOT authentic checkpoint statistics")


section("5. VERIFY NEWLINE TOKENIZATION")

newline = result["newline_tokenization"]

require(
    newline["plain_token_count"] == 19,
    "Unexpected plain instruction token count"
)
require(
    newline["newline_token_count"] == 20,
    "Unexpected newline instruction token count"
)
require(
    newline["new_line_changes_token_ids"] is True,
    "Newline did not affect tokenization"
)
require(
    newline["newline_token_sequence_extends_plain"] is True,
    "Unexpected tokenizer sequence relationship"
)

print("PASS: plain instruction = 19 tokens")
print("PASS: newline instruction = 20 tokens")
print("PASS: newline sequence extends plain sequence")
print("NOTE: canonical tokenizer identity still unverified")


section("6. VERIFY SCIENTIFIC RESTRICTIONS")

for name, record in (
    ("initial_audit", audit),
    ("typed_probe", probe),
):
    require(
        record["optimizer_steps"] == 0,
        "Unexpected optimizer steps: " + name
    )
    require(
        record["adapter_conditioning_authorized"] is False,
        "Unexpected adapter authorization: " + name
    )
    require(
        record["training_readiness"] is False,
        "Unexpected training readiness: " + name
    )

    for gate in ("G5", "G6", "G7"):
        require(
            record["gates"][gate] == "UNVERIFIED",
            "Gate unexpectedly promoted: " + name
        )

require(
    probe["actual_libero_action_scaling_verified"] is False,
    "Actual action scaling prematurely verified"
)
require(
    probe["canonical_dataset_statistics_verified"] is False,
    "Dataset statistics prematurely authenticated"
)
require(
    probe["canonical_tokenizer_identity_verified"] is False,
    "Tokenizer provenance prematurely verified"
)
require(
    probe["policy_inference_executed_this_step"] is False,
    "Unexpected policy inference"
)
require(
    probe["robot_actions_executed"] is False,
    "Unexpected robot execution"
)

print("PASS: canonical training statistics UNVERIFIED")
print("PASS: actual LIBERO action scaling UNVERIFIED")
print("PASS: canonical tokenizer identity UNVERIFIED")
print("PASS: no checkpoint loading or inference this block")
print("PASS: no simulator or hardware execution")
print("PASS: non-oracle reasoning generator UNVERIFIED")
print("PASS: adapter conditioning DENIED")
print("PASS: G5/G6/G7 UNVERIFIED")
print("PASS: training readiness FALSE")
print("PASS: optimizer steps ZERO")


section("7. CREATE RESEARCH NOTE")

recorded = datetime.fromisoformat(
    probe["execution_recorded_at"]
)

require(
    recorded.tzinfo is not None,
    "Experiment timestamp lacks timezone"
)

note = f"""# Day 37 Block 1 — Tokenizer and Normalization Validation

**Experiment date:** {recorded.date().isoformat()}

**Baseline commit:** `{BASELINE}`

## Research Objective

Investigate the tokenizer, state normalization and
action postprocessing requirements of the SmolVLA
checkpoint previously used for genuine CPU inference.

This block does not execute the policy or robot.

## 1. Local Tokenizer Assets

Local tokenizer files were inventoried and fingerprinted
with SHA-256.

Original configured VLM:

`{audit['original_vlm_identifier']}`

The local GPT2Tokenizer loaded with a vocabulary
of 49,280 entries.

The tokenizer's canonical pretrained identity
remains UNVERIFIED. File hashes alone do not
prove official checkpoint provenance.

## 2. Policy Normalization Configuration

The original SmolVLA configuration declares:

| Feature | Normalization |
|---|---|
| VISUAL | IDENTITY |
| STATE | MEAN_STD |
| ACTION | MEAN_STD |

The processor pipeline contains a NormalizerProcessorStep.

The action postprocessor contains:

1. UnnormalizerProcessorStep
2. DeviceProcessorStep

No authenticated checkpoint-associated dataset
normalization statistics were identified by the
bounded file search.

A missing result from this bounded search is not
proof that the statistics do not exist elsewhere.

## 3. Correcting the Postprocessor Input Type

The first synthetic probe incorrectly passed
a dictionary to the postprocessor.

It failed because the installed postprocessor
expects PolicyAction.

The corrected experiment established that
PolicyAction is an alias of torch.Tensor in
the installed LeRobot version.

## 4. Typed No-Statistics Experiment

A synthetic float32 tensor of shape [1,50,7]
was passed to the postprocessor with
dataset_stats=None.

Result:

- Typed postprocessor execution: PASS
- Output shape: [1,50,7]
- Finite output: PASS
- Output unchanged: TRUE
- Maximum absolute difference: 0.0

This establishes identity behavior in the tested
no-statistics scenario only.

## 5. Explicit Artificial Statistics

The diagnostic used artificial action means:

`{synthetic['artificial_mean']}`

Artificial action standard deviations:

`{synthetic['artificial_std']}`

The resulting postprocessor output matched:

`action * artificial_std + artificial_mean`

Maximum observed deviation: **0.0**.

This verifies the implemented transformation in the
tested synthetic case. The artificial statistics are
NOT checkpoint-associated training statistics and
must NOT be substituted into actual LIBERO evaluation.

## 6. Tokenizer Newline Test

- Plain recorded instruction: 19 tokens
- Same instruction with trailing newline: 20 tokens
- Newline changes token IDs: TRUE
- The newline tokenization extends the plain sequence: TRUE

This explains the observed token-count change in
the tested local tokenizer pipeline.

## 7. Scientific Interpretation

Day 36 established successful pretrained SmolVLA
inference, producing a finite action chunk [1,50,7].

Day 37 Block 1 demonstrates that action
unnormalization can be a non-identity transformation
when statistics are supplied.

Therefore, the earlier finite predictions
must not yet be interpreted as properly scaled
LIBERO robot commands.

Correct state normalization, action unnormalization,
statistics provenance, and action units remain
to be established.

## 8. Remaining Restrictions

- Canonical tokenizer identity: UNVERIFIED
- Authentic training normalization statistics: UNVERIFIED
- Actual LIBERO action calibration: UNVERIFIED
- Global policy input enforcement: UNVERIFIED
- Runtime instruction authenticity: UNVERIFIED
- Non-oracle reasoning generator: UNVERIFIED
- Live causal availability: UNVERIFIED
- Global adapter enforcement: UNVERIFIED
- Adapter conditioning: DENIED
- G5/G6/G7: UNVERIFIED
- Training readiness: FALSE
- Optimizer steps: ZERO
- Learned training: NOT PERFORMED

## 9. Next Research Activity

Block 2 should trace the actual LeRobot normalization
statistics contract, identify the checkpoint's intended
state/action statistics, and inspect how processed actions
are converted into LIBERO control inputs.

Do not conduct a task-success evaluation using
invented normalization statistics.

## Evidence SHA-256

- Initial audit script:
  `{digest(ROOT / AUDIT_SCRIPT)}`
- Initial audit JSON:
  `{digest(ROOT / AUDIT_JSON)}`
- Typed probe script:
  `{digest(ROOT / PROBE_SCRIPT)}`
- Typed probe JSON:
  `{digest(ROOT / PROBE_JSON)}`
"""

note_path = ROOT / NOTE
note_path.parent.mkdir(parents=True, exist_ok=True)

with note_path.open("x", encoding="utf-8") as stream:
    stream.write(note.rstrip("\n") + "\n")

print("PASS: Block 1 research note saved")


section("8. VERIFY EXACT ARTIFACT SCOPE")

require(
    status() == {"?? " + name for name in ARTIFACTS},
    "Unexpected working-tree modifications: "
    + repr(sorted(status()))
)

for relative in sorted(ARTIFACTS):
    path = ROOT / relative

    require(
        path.is_file()
        and not path.is_symlink()
        and path.stat().st_size > 0,
        "Invalid research artifact: " + relative
    )

    print("PASS:", relative)

print("PASS: exactly six Block 1 research artifacts")
print("PASS: no unrelated modifications")


section("9. STAGE AND COMMIT")

run_git("add", "--", *sorted(ARTIFACTS))

staged = set(
    git("diff", "--cached", "--name-only").splitlines()
)

require(
    staged == ARTIFACTS,
    "Unexpected staged files"
)

run_git("diff", "--cached", "--check")
run_git("diff", "--cached", "--stat")

print("PASS: exact six-file staging allowlist")
print("PASS: Git whitespace validation")

run_git(
    "commit",
    "-m",
    "Day 37 Block 1: validate tokenizer and action normalization",
)

commit = git("rev-parse", "--short", "HEAD")

print("PASS: Block 1 committed")
print("Commit:", commit)


section("10. PUSH TO PRIVATE GITHUB")

run_git("push", "origin", "main")

require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "Repository synchronization failed"
)

require(
    not status(),
    "Working tree not clean"
)

print("PASS: pushed to private GitHub")
print("PASS: HEAD equals origin/main")
print("PASS: working tree clean")


section("DAY 37 BLOCK 1 — FINAL RESEARCH STATUS")

print("Block 1: CLOSED")
print("Block 2: PENDING")
print("Block 3: PENDING")
print("Block 4: PENDING")
print("Commit:", commit)

print("Local tokenizer assets: FINGERPRINTED")
print("Tokenizer newline behavior: VERIFIED IN TEST")
print("No-stats postprocessor behavior: IDENTITY IN TEST")
print("Artificial MEAN_STD unnormalization: VERIFIED IN TEST")

print("Authentic dataset statistics: UNVERIFIED")
print("Actual LIBERO action calibration: UNVERIFIED")
print("Canonical tokenizer identity: UNVERIFIED")
print("Previous pretrained SmolVLA inference: VERIFIED")
print("Non-oracle reasoning generator: UNVERIFIED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")

section("DAY 37 BLOCK 1 RESEARCH CLOSURE COMPLETE")
