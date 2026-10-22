"""Day 27 Block 4: final gate review and research reporting.

Consolidates existing experiment evidence only.
No model loading, optimization, or learned training.
"""

from pathlib import Path
from datetime import date
import ast
import hashlib
import json
import subprocess

ROOT = Path(__file__).resolve().parents[2]

BASELINE = "a7d1751"
RESEARCH_DAY = 27
RESEARCH_DATE = "2026-10-25"

SCRIPT = "experiments/day27/04_close_day27.py"
EVIDENCE = "outputs/day27/04_final_gate_review.json"
NOTE = "notes/day27_block4_final_research_closure.md"
DAILY = f"reports/daily/{RESEARCH_DATE}.md"
PROGRESS = f"reports/daily/{RESEARCH_DATE}_progress.md"

ARTIFACTS = {SCRIPT, EVIDENCE, NOTE, DAILY, PROGRESS}

SOURCES = {
    "day27_block1":
        "outputs/day27/01_observation_source_audit.json",
    "day27_block2":
        "outputs/day27/02_libero_observation_reader_verification.json",
    "day27_block3":
        "outputs/day27/03_tensor_continuity_gpu.json",
    "day26_final":
        "outputs/day26/04_final_gate_review.json",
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


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


def load_json(relative):
    path = ROOT / relative

    require(
        path.is_file(),
        "Missing research evidence: " + relative,
    )

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def write_new(relative, content):
    path = ROOT / relative

    require(
        not path.exists(),
        "Refusing to overwrite: " + relative,
    )

    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(
        content.rstrip("\n") + "\n",
        encoding="utf-8",
    )


section("DAY 27 BLOCK 4 — FINAL RESEARCH CLOSURE")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Block 3 closing commit",
)

require(
    git("branch", "--show-current") == "main",
    "Expected main branch",
)

require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "Local and remote-tracking branches differ",
)

require(
    git("config", "user.email") ==
    "yahyarimi01@gmail.com",
    "Unexpected Git author identity",
)

require(
    set(
        git(
            "status",
            "--porcelain",
            "--untracked-files=all",
        ).splitlines()
    ) == {"?? " + SCRIPT},
    "Unexpected working-tree changes",
)

require(
    not git("diff", "--cached", "--name-only"),
    "Unexpected staged changes",
)

ast.parse(
    (ROOT / SCRIPT).read_text(encoding="utf-8")
)

require(
    date.fromisoformat(RESEARCH_DATE).weekday() == 6,
    "Research report date does not match Sunday",
)

print("PASS: Block 3 closing commit verified")
print("PASS: repository synchronized and clean")
print("PASS: prior research evidence unchanged")


section("1. VERIFY ALL DAY 27 EXPERIMENT SOURCES")

for name, relative in SOURCES.items():
    require(
        (ROOT / relative).is_file(),
        "Missing source: " + name,
    )
    print("PASS:", relative)

b1 = load_json(SOURCES["day27_block1"])
b2 = load_json(SOURCES["day27_block2"])
b3 = load_json(SOURCES["day27_block3"])
previous = load_json(SOURCES["day26_final"])

for block_number, record, baseline in (
    (1, b1, "83c74ea"),
    (2, b2, "86190cd"),
    (3, b3, "81ed166"),
):
    require(
        record["research_day"] == RESEARCH_DAY,
        f"Block {block_number}: incorrect research day",
    )
    require(
        record["block"] == block_number,
        f"Block {block_number}: incorrect block number",
    )
    require(
        record["baseline_commit"] == baseline,
        f"Block {block_number}: unexpected baseline",
    )

require(
    b1["status"] ==
    "OBSERVATION_SOURCE_INVENTORY_PASSED",
    "Block 1 audit incomplete",
)
require(
    b2["status"] ==
    "CONTROLLED_LIBERO_READER_TESTS_PASSED",
    "Block 2 reader verification incomplete",
)
require(
    b3["status"] ==
    "LOCAL_TENSOR_CONTINUITY_GPU_TESTS_PASSED",
    "Block 3 GPU verification incomplete",
)

print("PASS: Blocks 1–3 have verified evidence")
print("PASS: chronological Git baselines consistent")


section("2. VERIFY SOURCE-OWNERSHIP AUDIT")

for field in (
    "direct_libero_reader_identified",
    "current_timestep_source_indexing_verified",
    "expert_actions_separate_target_identified",
    "offline_instruction_source_identified",
):
    require(
        b1[field] is True,
        "Source audit failed: " + field,
    )

require(
    len(b1["source_categories"]) == 4,
    "Source-category inventory incomplete",
)

require(
    all(
        entry["trusted_origin_verified"] is False
        for entry in b1["source_categories"]
    ),
    "Unexpected source authenticity assertion",
)

print("PASS: four observation-source categories audited")
print("PASS: direct LIBERO reader identified")
print("PASS: no unverified source treated as authenticated")


section("3. VERIFY CONTROLLED LIBERO READER")

require(
    b2["input_source"] == "actual_local_libero_hdf5",
    "Block 2 did not use local LIBERO HDF5",
)

require(
    b2["split"] == "train",
    "Expected TRAIN episode",
)

require(
    b2["read_episode_id"] == "demo_0",
    "Unexpected episode",
)

require(
    b2["read_timestep"] == 19,
    "Unexpected timestep",
)

require(
    b2["negative_tests_passed"] == 12,
    "Expected twelve reader negative tests",
)

require(
    len(set(b2["negative_test_names"])) == 12,
    "Duplicate reader test names",
)

require(
    b2["repeat_read_fingerprint_consistent"] is True,
    "Repeated local read mismatch",
)

for field in (
    "reader_accessed_expert_actions",
    "reader_accessed_gold_annotations",
    "original_dataset_authenticity_verified",
    "actual_physical_capture_time_verified",
):
    require(
        b2[field] is False,
        "Reader made unsupported claim: " + field,
    )

print("PASS: real TRAIN HDF5 observation read")
print("PASS: repeated-read fingerprints consistent")
print("PASS: 12 reader negative tests passed")
print("PASS: expert actions and gold reasoning excluded")


section("4. VERIFY SOURCE-TO-TENSOR CONTINUITY")

require(
    b3["input_source"] == "real_local_libero_hdf5",
    "Block 3 source mismatch",
)

require(
    b3["source_episode"] == b2["read_episode_id"],
    "Episode mismatch between Blocks 2 and 3",
)

require(
    b3["source_timestep"] == b2["read_timestep"],
    "Timestep mismatch between Blocks 2 and 3",
)

require(
    b3["source_observation_sha256"] ==
    b2["observation_sha256"],
    "Source observation fingerprints differ",
)

require(
    b3["local_source_reread_consistent"] is True,
    "Source-to-tensor reread failed",
)

require(
    b3["day23_preprocessing_contract_used"] is True,
    "Expected preprocessing was not used",
)

require(
    b3["continuity_negative_tests_passed"] == 14,
    "Expected fourteen continuity negative tests",
)

require(
    len(set(b3["continuity_negative_test_names"])) == 14,
    "Duplicate continuity tests",
)

for field in (
    "bridge_excluded_task_instruction",
    "bridge_excluded_expert_actions",
    "bridge_excluded_gold_reasoning",
):
    require(
        b3[field] is True,
        "Observation bridge exclusion failed: " + field,
    )

print("PASS: source fingerprints agree across blocks")
print("PASS: tensor preprocessing and reread consistent")
print("PASS: 14 continuity negative tests passed")
print("PASS: forged tensors with matching recomputed digest rejected")


section("5. VERIFY GPU GUARD AND PARAMETER INTEGRITY")

require(
    b3["compute_device"] == "cuda",
    "CUDA execution not verified",
)

require(
    b3["gpu_details"]["cuda_available"] is True,
    "CUDA availability missing",
)

require(
    "RTX 3050" in b3["gpu_details"]["name"],
    "Unexpected GPU",
)

require(
    b3["guard_negative_tests_passed"] == 4,
    "Expected four GPU guard negative tests",
)

for field in (
    "guard_denied_all_tested_requests",
    "projection_output_unchanged",
    "projection_parameters_unchanged",
    "adapter_parameters_unchanged",
    "parameter_gradients_absent",
):
    require(
        b3[field] is True,
        "GPU isolation verification failed: " + field,
    )

require(
    b3["unexpected_forward_hooks"] == 0,
    "Unexpected projection hooks",
)

print("PASS: RTX 3050 GPU diagnostics verified")
print("PASS: 4 guard negative tests passed")
print("PASS: projection outputs and parameters unchanged")
print("PASS: adapter parameters unchanged")
print("PASS: no unexpected hooks or gradients")


section("6. VERIFY SCIENTIFIC RESTRICTIONS")

for name, record in (
    ("Block 1", b1),
    ("Block 2", b2),
    ("Block 3", b3),
):
    require(
        record["g5_status"] == "UNVERIFIED",
        f"{name}: G5 prematurely promoted",
    )
    require(
        record["training_readiness"] is False,
        f"{name}: training prematurely authorized",
    )
    require(
        record["optimizer_steps"] == 0,
        f"{name}: unexpected optimizer steps",
    )
    require(
        record["training_performed"] is False,
        f"{name}: training incorrectly reported",
    )

for field in (
    "original_dataset_authenticated",
    "physical_capture_time_verified",
    "runtime_task_instruction_authenticated",
    "non_oracle_reasoning_generator_verified",
    "global_adapter_integration_verified",
    "adapter_conditioning_authorized",
    "full_smolvla_loaded",
    "native_action_loss_used",
    "optimizer_created",
):
    require(
        b3[field] is False,
        "Block 3 unsupported assertion: " + field,
    )

for gate in ("G5", "G6", "G7"):
    require(
        previous["gates"][gate] == "UNVERIFIED",
        "Previous gate status inconsistent: " + gate,
    )

require(
    previous["training_readiness"] is False,
    "Previous training readiness inconsistent",
)

print("PASS: dataset authenticity remains UNVERIFIED")
print("PASS: runtime task-instruction provenance UNVERIFIED")
print("PASS: non-oracle reasoning generator UNVERIFIED")
print("PASS: global adapter integration UNVERIFIED")
print("PASS: no full SmolVLA inference or training")
print("PASS: G5/G6/G7 remain UNVERIFIED")


section("7. SAVE FINAL GATE REVIEW")

source_hashes = {
    relative: sha256(ROOT / relative)
    for relative in SOURCES.values()
}

decision = {
    "research_day": RESEARCH_DAY,
    "research_date": RESEARCH_DATE,
    "starting_commit": BASELINE,
    "status": "DAY27_EVIDENCE_REVIEW_PASSED",
    "completed_blocks": [1, 2, 3, 4],
    "observation_source_inventory_verified": True,
    "local_libero_reader_verified": True,
    "actual_local_dataset_observation_read": True,
    "selected_split": "train",
    "selected_episode": b2["read_episode_id"],
    "selected_timestep": b2["read_timestep"],
    "reader_negative_tests_passed": 12,
    "local_source_reread_consistent": True,
    "source_to_tensor_continuity_verified": True,
    "continuity_negative_tests_passed": 14,
    "gpu_adapter_guard_negative_tests_passed": 4,
    "gpu_device": b3["gpu_details"]["name"],
    "guarded_interface_denied_tested_requests": True,
    "tested_projection_and_adapter_integrity_verified": True,
    "original_dataset_authenticated": False,
    "physical_capture_time_verified": False,
    "runtime_task_instruction_authenticated": False,
    "non_oracle_reasoning_generator_verified": False,
    "global_adapter_integration_verified": False,
    "adapter_conditioning_authorized": False,
    "full_smolvla_loaded_in_day27": False,
    "native_action_loss_used_in_day27": False,
    "learned_checkpoint_verified_in_day27": False,
    "remaining_requirements": [
        "Establish independent source and acquisition provenance",
        "Verify runtime task-instruction provenance",
        "Review dataset file-substitution and filesystem race risks",
        "Validate source-to-policy-input continuity at actual inference",
        "Implement a legitimate non-oracle reasoning generator",
        "Audit all adapter-hook bypass paths and global enforcement",
        "Verify genuinely learned checkpoint and training pipeline",
        "Complete outstanding G5, G6, and G7 requirements",
    ],
    "gates": {
        "G1": "VERIFIED_WITH_PREVIOUS_SCOPE",
        "G2": "VERIFIED_FOR_TEN_REFERENCE_ANNOTATIONS_ONLY",
        "G3": "VERIFIED",
        "G4": "VERIFIED",
        "G5": "UNVERIFIED",
        "G6": "UNVERIFIED",
        "G7": "UNVERIFIED",
    },
    "optimizer_steps": 0,
    "training_performed": False,
    "training_readiness": False,
    "source_sha256": source_hashes,
}

write_new(
    EVIDENCE,
    json.dumps(decision, indent=2),
)

print("PASS: final gate-review evidence saved")


section("8. SAVE DETAILED DAILY RESEARCH REPORT")

daily = """# Daily Research Report — October 25, 2026

**Research Day:** 27

**Thesis:** Improving Causal Reasoning–Action Faithfulness
in Vision–Language–Action Models for Robotic Manipulation.

## Research Objective

Develop a reproducible observation-source pathway linking
local LIBERO-Spatial HDF5 observations to model-ready tensors,
while preventing inference-time contamination from expert
actions and ground-truth reasoning.

## Block 1 — Observation-Source Audit

Audited four observation-source categories:

1. Direct LIBERO HDF5 observations.
2. Caller-supplied observation tensors and metadata.
3. Runtime robot-sensor observations.
4. Offline gold reasoning and supervised expert actions.

Identified the existing HDF5 reader and current-timestep
observation indexing.

Confirmed that caller-supplied metadata and hashes do not
independently authenticate source ownership or capture time.

**Commit:** `86190cd`.

## Block 2 — Controlled LIBERO Observation Reader

Implemented:

`src/reasoning/libero_observation_reader.py`

The reader:

- Restricts access to named HDF5 files under the local
  LIBERO-Spatial dataset directory.
- Requires an episode listed in the Day 21 TRAIN split.
- Rejects malformed paths, episodes, and timesteps.
- Reads only two camera images and the current robot state.
- Excludes expert actions, gold reasoning, rewards, and dones.
- Creates a local HDF5 read receipt and observation fingerprint.

Tested a real approved TRAIN episode:

- Episode: `demo_0`
- Timestep: `19`
- Observation fields: two RGB cameras, end-effector state,
  and gripper state.

**Results:** Twelve negative tests passed. Repeated local
reads produced consistent fingerprints.

**Limitation:** The receipt describes a local dataset read;
it is not independent authentication of original acquisition.

**Commit:** `81ed166`.

## Block 3 — Source-to-Tensor Continuity and GPU Safety

Implemented:

`src/reasoning/libero_tensor_bridge.py`

Reconstructed the Day 23 preprocessing pipeline:

- RGB cameras to `[1, 3, 256, 256]` float32 tensors.
- End-effector and gripper state to `[1, 8]`.
- Bilinear resizing and documented image-axis flipping.

The bridge deliberately excludes task instructions,
expert actions, and gold reasoning from its output.

A verifier re-read the local HDF5 source and independently
reconstructed expected model-ready tensors.

**Continuity results:**

- Local reread consistency verified.
- Fourteen negative tests passed.
- Modified camera frames and robot states rejected.
- Invalid tensor shapes and dtypes rejected.
- Unexpected future, action, and reasoning fields rejected.
- Modified tensors with recomputed matching hashes rejected
  when compared against the local dataset reread.

**GPU isolation results:**

- NVIDIA RTX 3050 used.
- Four guarded adapter tests passed.
- Tested projection outputs and parameters unchanged.
- Adapter parameters unchanged.
- No unexpected forward hooks or gradients.

**Limitation:** No complete SmolVLA inference was executed.
The historical direct adapter hook is not globally disabled.

**Commit:** `a7d1751`.

## Block 4 — Final Gate Review and Reporting

Reviewed all three research blocks, validated experiment
evidence, and produced this report and the advisor-ready
daily progress summary.

No training was initiated.

## Experimental Results

| Research check | Result |
|---|---|
| Observation-source inventory | Verified |
| Real local LIBERO observation read | Verified |
| Reader negative tests | 12 passed |
| Source-to-tensor continuity | Verified |
| Tensor continuity negative tests | 14 passed |
| GPU adapter-guard tests | 4 passed |
| Tested parameter isolation | Verified |
| Original dataset authenticity | Unverified |
| Physical capture timestamp | Unverified |
| Runtime instruction provenance | Unverified |
| Non-oracle reasoning generator | Unverified |
| Global adapter integration | Unverified |
| Optimizer steps | 0 |

## Scientific Interpretation

Day 27 provides stronger evidence of local source-to-tensor
continuity than the self-attested metadata checks developed
on Day 26.

Nevertheless, rereading the same local dataset cannot
independently establish that the dataset is original,
immutable, or free from source substitution.

The tests also do not demonstrate improved LIBERO success
rates or causal reasoning–action faithfulness.

## Remaining Research Risks

- Dataset acquisition and source ownership are unauthenticated.
- Filesystem substitution and concurrent source mutation
  have not been comprehensively eliminated.
- Task-instruction provenance is not authenticated.
- Non-oracle inference-time reasoning remains unavailable.
- Adapter guard protections have not been established
  across all historical injection paths.
- The complete learning pipeline is not yet verified.

## Research Gates

- G1: Verified within established earlier scope.
- G2: Verified for ten approved annotations only.
- G3: Verified.
- G4: Verified.
- G5: **UNVERIFIED**.
- G6: **UNVERIFIED**.
- G7: **UNVERIFIED**.
- Training readiness: **FALSE**.
- Optimizer steps: **ZERO**.
- Learned training: **NOT PERFORMED**.

## Next Research Direction

Investigate stronger dataset-source binding and source
substitution risks, then establish legitimate provenance
for runtime task instructions.

Only after these foundations are validated should we
attempt an observation-based non-oracle reasoning source
and its controlled integration with SmolVLA.

## Git Evidence

- Block 1: `86190cd`
- Block 2: `81ed166`
- Block 3: `a7d1751`
- Final closure: see Git commit containing this report.
"""

write_new(DAILY, daily)

print("PASS: detailed daily research report saved")


section("9. SAVE ADVISOR-READY PROGRESS SUMMARY")

progress = """# Research Progress — October 25, 2026

**Completed:** Developed a controlled read-only LIBERO
observation reader and a source-to-tensor continuity bridge.
Verified camera and robot-state preprocessing against direct
rereads of the local HDF5 dataset.

**Experimental results:** Twelve reader negative tests,
fourteen tensor-continuity negative tests, and four RTX 3050
adapter-guard tests passed. Modified tensors with recomputed
hashes were detected by local source comparison. The tested
projection and adapter parameters remained unchanged.

**Research limitation:** Local reread consistency does not
independently authenticate the original dataset, acquisition
time, or runtime instruction source. No validated non-oracle
reasoning generator or globally enforced adapter integration
has been demonstrated.

**Next research target:** Investigate dataset source-substitution
risks and establish a stronger observation and instruction
provenance contract before reasoning integration.

**Gate status:** G5/G6/G7 UNVERIFIED.
Training readiness FALSE. Optimizer steps ZERO.
"""

write_new(PROGRESS, progress)

print("PASS: advisor-ready progress summary saved")


section("10. SAVE FINAL RESEARCH NOTE")

note = f"""# Day 27 Block 4 — Final Research Closure

Starting commit: `{BASELINE}`.

## Verified Evidence

- Four observation-source categories audited.
- Controlled reader accessed real TRAIN HDF5 observations.
- Twelve reader negative tests passed.
- Source-to-tensor reread consistency verified.
- Fourteen tensor-continuity negative tests passed.
- Four guarded adapter checks passed on RTX 3050 CUDA.
- Tested projection outputs and parameters remained unchanged.
- No unexpected forward hooks or gradients were introduced.

## Scientific Limits

The results establish local HDF5 source-to-tensor continuity.

They do not prove original dataset authenticity, actual
physical capture time, or immutable source ownership.

Runtime instruction provenance and genuine non-oracle
reasoning generation remain unverified.

Global protection against direct historical adapter-hook
use has not been established.

No full SmolVLA inference, optimizer steps, or learned
training were performed in Day 27.

## Research Reports

- Detailed daily report: `{DAILY}`
- Advisor progress summary: `{PROGRESS}`
- Gate evidence: `{EVIDENCE}`

No additional weekly report is due for this Sunday session.

## Gate Decision

- G5: **UNVERIFIED**
- G6: **UNVERIFIED**
- G7: **UNVERIFIED**
- Training readiness: **FALSE**
- Optimizer steps: **ZERO**
- Learned training: **NOT PERFORMED**

## Next Target

Review dataset source-substitution risks and trusted task
instruction acquisition before attempting authorized
inference-time reasoning integration.
"""

write_new(NOTE, note)

print("PASS: final research note saved")


section("11. STAGE AND VALIDATE ARTIFACTS")

status = set(
    git(
        "status",
        "--porcelain",
        "--untracked-files=all",
    ).splitlines()
)

require(
    status == {
        "?? " + relative for relative in ARTIFACTS
    },
    "Unexpected working-tree artifact scope",
)

run_git("add", "--", *sorted(ARTIFACTS))

staged = set(
    git(
        "diff",
        "--cached",
        "--name-only",
    ).splitlines()
)

require(
    staged == ARTIFACTS,
    "Staged artifact allowlist mismatch",
)

run_git("diff", "--cached", "--check")
run_git("diff", "--cached", "--stat")

print("PASS: exactly five artifacts staged")
print("PASS: Git whitespace checks passed")


section("12. COMMIT FINAL DAY 27 EVIDENCE")

run_git(
    "commit",
    "-m",
    "Day 27 Block 4: finalize observation provenance research",
)

commit = git("rev-parse", "--short", "HEAD")

print("PASS: final Day 27 evidence committed")
print("Commit:", commit)


section("13. PUSH TO PRIVATE GITHUB")

run_git("push", "origin", "main")

require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "Git push synchronization failed",
)

require(
    not git("status", "--porcelain"),
    "Working tree not clean",
)

print("PASS: pushed to private GitHub")
print("PASS: HEAD equals origin/main")
print("PASS: working tree clean")


section("DAY 27 — FINAL RESEARCH STATUS")

print("Block 1: CLOSED")
print("Block 2: CLOSED")
print("Block 3: CLOSED")
print("Block 4: CLOSED")
print("Daily research report: SAVED")
print("Advisor progress summary: SAVED")
print("Final gate review: SAVED")
print("Commit:", commit)
print("G5: UNVERIFIED")
print("G6: UNVERIFIED")
print("G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")
print("Learned training performed: NO")

section("DAY 27 RESEARCH CLOSURE COMPLETE")
