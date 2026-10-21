"""Day 23 Block 2: real-checkpoint ownership verification, no training."""

from pathlib import Path
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from src.causal_vla.reasoning_loss import (
    FiveFieldReasoningHead, ReasoningHeadSizes
)
from src.reasoning.learned_state_adapter import ReasoningStateAdapter
from src.causal_vla.parameter_isolation import (
    IsolationError, configure_isolation,
    validate_isolation, validate_optimizer
)

CHECKPOINT = Path.home() / "msc_thesis/checkpoints/smolvla_libero"
BACKBONE = Path.home() / "msc_thesis/checkpoints/smolvlm_backbone_assets"

def require(value, message):
    if not value:
        raise RuntimeError(message)

def git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=ROOT, text=True
    ).strip()

def count(params):
    return sum(p.numel() for p in params)

def reject(label, operation):
    try:
        operation()
    except IsolationError:
        print("PASS rejected:", label)
        return
    raise RuntimeError("Invalid configuration accepted: " + label)

print("=" * 72)
print("DAY 23 BLOCK 2 — REAL SMOLVLA PARAMETER OWNERSHIP")
print("=" * 72)

require(git("rev-parse", "--short", "HEAD") == "19196fb",
        "Unexpected Git baseline")
require(git("branch", "--show-current") == "main",
        "Unexpected branch")
require(git("config", "user.email") == "yahyarimi01@gmail.com",
        "Incorrect Git author email")

require((CHECKPOINT / "model.safetensors").is_file(),
        "Missing local checkpoint weights")
require((BACKBONE / "config.json").is_file(),
        "Missing local backbone configuration")

config = PreTrainedConfig.from_pretrained(
    str(CHECKPOINT), local_files_only=True
)
config.device = "cpu"
config.load_vlm_weights = False
config.vlm_model_name = str(BACKBONE)

require(int(config.chunk_size) == 50, "Unexpected action chunk")
require(tuple(config.output_features["action"].shape) == (7,),
        "Unexpected action dimension")

print("Loading verified local SmolVLA checkpoint...")

with torch.no_grad():
    policy = SmolVLAPolicy.from_pretrained(
        str(CHECKPOINT), config=config,
        local_files_only=True, strict=True
    )
policy.eval()

base_total = count(policy.parameters())
base_initial_trainable = count(
    p for p in policy.parameters() if p.requires_grad
)

require(base_total == 604934176, "Backbone count mismatch")
require(base_initial_trainable == 97451872,
        "Unexpected initial backbone flags")

contract = json.loads(
    (ROOT / "outputs/day22/03_reasoning_loss_integration_contract.json")
    .read_text()
)
v = contract["vocabularies"]

sizes = ReasoningHeadSizes(
    q=len(v["q"]),
    e=len(v["e_train_only"]),
    rho_subject=len(v["rho_subject_train_only"]),
    rho_relation=len(v["rho_relation"]),
    rho_reference=len(v["rho_reference_train_only"]),
    u_arm=len(v["u_arm"]),
    u_gripper=len(v["u_gripper"]),
    g=len(v["g"]),
)

torch.manual_seed(2302)
head = FiveFieldReasoningHead(hidden_size=960, sizes=sizes)

# This remains a historical diagnostic adapter configuration.
# It is not an approved mapping of current five-field annotations.
adapter = ReasoningStateAdapter(
    vocab_sizes=(2, 3, 2, 3, 2),
    hidden_size=960,
    embedding_dim=16
)

approved = configure_isolation(
    policy, head, adapter, include_adapter=False
)

require(count(approved.values()) == 44206,
        "Auxiliary parameter allowlist mismatch")
require(count(head.parameters()) == 47089,
        "Reasoning-head count mismatch")
require(count(adapter.parameters()) == 1000672,
        "Historical adapter count mismatch")

require(all(not p.requires_grad for p in policy.parameters()),
        "Backbone is not entirely frozen")
require(all(not p.requires_grad for p in adapter.parameters()),
        "Unapproved adapter is trainable")
require(all(not p.requires_grad
            for p in head.u_gripper_head.parameters()),
        "Unsupported gripper subhead is trainable")

optimizer = torch.optim.AdamW(
    list(approved.values()), lr=0.0001
)
require(validate_optimizer(optimizer, approved),
        "Optimizer membership mismatch")

print("PASS: real pretrained backbone frozen")
print("PASS: 604,934,176 pretrained parameters frozen")
print("PASS: 44,206 approved auxiliary trainable parameters")
print("PASS: masked gripper subhead excluded")
print("PASS: historical adapter frozen")
print("PASS: real-model optimizer ownership validated")

print("\nREAL-CHECKPOINT NEGATIVE TESTS")

base_parameter = next(policy.parameters())

try:
    base_parameter.requires_grad_(True)
    reject(
        "accidental pretrained parameter unfreeze",
        lambda: validate_isolation(policy, head, adapter)
    )
finally:
    base_parameter.requires_grad_(False)

rogue_optimizer = torch.optim.AdamW(
    list(approved.values()) + [base_parameter],
    lr=0.0001
)
reject(
    "pretrained parameter included in optimizer",
    lambda: validate_optimizer(rogue_optimizer, approved)
)

gripper_parameter = head.u_gripper_head.weight

try:
    gripper_parameter.grad = torch.zeros_like(gripper_parameter)
    reject(
        "unexpected gradient on frozen gripper subhead",
        lambda: validate_isolation(policy, head, adapter)
    )
finally:
    gripper_parameter.grad = None

require(
    len(validate_isolation(policy, head, adapter)) == len(approved),
    "Final allowlist validation failed"
)

require(all(p.grad is None for p in policy.parameters()),
        "Unexpected backbone gradients")
require(all(p.grad is None for p in head.parameters()),
        "Unexpected reasoning-head gradients")
require(all(p.grad is None for p in adapter.parameters()),
        "Unexpected adapter gradients")

preflight = json.loads(
    (ROOT / "outputs/day23/02_g5_isolation_preflight.json")
    .read_text()
)
require(preflight["negative_tests_passed"] == 7,
        "Preflight test count inconsistent")

result = {
    "day": 23,
    "block": 2,
    "starting_commit": "19196fb",
    "checkpoint": str(CHECKPOINT),
    "backbone_total": base_total,
    "backbone_initial_trainable": base_initial_trainable,
    "backbone_frozen_after_configuration": base_total,
    "backbone_trainable_after_configuration": 0,
    "reasoning_head_total": 47089,
    "reasoning_head_approved_trainable": 44206,
    "masked_gripper_subhead": 2883,
    "historical_adapter_total": 1000672,
    "historical_adapter_trainable": 0,
    "optimizer_membership_verified": True,
    "surrogate_negative_tests_passed": 7,
    "real_checkpoint_negative_tests_passed": 3,
    "real_native_action_gradient_verified": False,
    "full_weight_integrity_comparison_performed": False,
    "optimizer_step_executed": False,
    "training_executed": False,
    "g5_status": "UNVERIFIED",
    "training_readiness": False
}

out = ROOT / "outputs/day23/03_g5_real_parameter_ownership.json"
out.write_text(json.dumps(result, indent=2) + "\n")

note = ROOT / "notes/day23_block2_parameter_isolation.md"
note.write_text(
    "# Day 23 — Block 2: Parameter Isolation\n\n"
    "Starting commit: `19196fb`.\n\n"
    "The real local SmolVLA checkpoint contains 604,934,176 "
    "parameters, all explicitly frozen for the auxiliary-only "
    "preflight.\n\n"
    "The reasoning head contains 47,089 parameters. Of these, "
    "44,206 are approved for auxiliary-gradient diagnostics, "
    "while 2,883 unsupported gripper-subhead parameters "
    "remain frozen.\n\n"
    "The historical adapter contains 1,000,672 parameters "
    "and remains frozen in auxiliary-only mode. Its categorical "
    "encoding is not approved for current annotation training.\n\n"
    "The parameter allowlist, optimizer membership, seven "
    "surrogate negative tests and three real-checkpoint negative "
    "tests passed.\n\n"
    "No optimizer step or learned training occurred. "
    "Real native-action-loss gradient ownership, complete weight "
    "integrity checks and further G5 evidence remain pending.\n\n"
    "**G5: UNVERIFIED. Training readiness: FALSE.**\n"
)

print("\nPASS: corrected preflight evidence reviewed")
print("PASS: real-checkpoint evidence saved")
print("PASS: Block 2 research note saved")
print("Optimizer step: NONE")
print("Training: NONE")
print("G5: UNVERIFIED")
print("BLOCK 2 REAL-CHECKPOINT AUDIT COMPLETE")
