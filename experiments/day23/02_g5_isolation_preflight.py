"""Day 23 Block 2: no-step parameter-isolation preflight."""

from pathlib import Path
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
from torch import nn

from src.causal_vla.reasoning_loss import (
    FiveFieldReasoningHead,
    ReasoningHeadSizes,
)
from src.reasoning.learned_state_adapter import ReasoningStateAdapter
from src.causal_vla.parameter_isolation import (
    IsolationError,
    configure_isolation,
    validate_isolation,
    validate_optimizer,
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def count(parameters):
    return sum(p.numel() for p in parameters)


def reject(label, fn):
    try:
        fn()
    except IsolationError:
        print("PASS rejected:", label)
        return
    raise AssertionError("Invalid configuration accepted: " + label)


print("=" * 72)
print("DAY 23 BLOCK 2 — PARAMETER ISOLATION PREFLIGHT")
print("=" * 72)

head_commit = subprocess.check_output(
    ["git", "rev-parse", "--short", "HEAD"],
    cwd=ROOT, text=True
).strip()

require(head_commit == "19196fb", "Unexpected Git baseline")

contract_path = ROOT / (
    "outputs/day22/03_reasoning_loss_integration_contract.json"
)

v = json.loads(contract_path.read_text())["vocabularies"]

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

# Small frozen-backbone surrogate for safeguard testing ONLY.
backbone = nn.Linear(8, 8)

head = FiveFieldReasoningHead(
    hidden_size=960,
    sizes=sizes,
)

# Historical Day 14 prototype configuration.
# NOT an approved encoding of current Day 20 annotations.
adapter = ReasoningStateAdapter(
    vocab_sizes=(2, 3, 2, 3, 2),
    hidden_size=960,
    embedding_dim=16,
)

head_total = count(head.parameters())
gripper_total = count(head.u_gripper_head.parameters())
adapter_total = count(adapter.parameters())

require(head_total == 47089, "Reasoning-head count mismatch")
require(gripper_total == 2883, "Gripper-subhead count mismatch")

print("Reasoning-head total:", head_total)
print("Unsupported gripper-subhead parameters:", gripper_total)
print("Historical prototype adapter parameters:", adapter_total)

print("\nAUXILIARY-ONLY ISOLATION")

approved = configure_isolation(
    backbone, head, adapter, include_adapter=False
)

approved_count = count(approved.values())

require(approved_count == 44206, "Auxiliary allowlist mismatch")
require(all(not p.requires_grad for p in backbone.parameters()),
        "Backbone not frozen")
require(all(not p.requires_grad
            for p in head.u_gripper_head.parameters()),
        "Unsupported gripper subhead not frozen")
require(all(not p.requires_grad for p in adapter.parameters()),
        "Unapproved adapter not frozen")

optimizer = torch.optim.AdamW(
    list(approved.values()), lr=0.0001
)

validate_optimizer(optimizer, approved)

print("PASS: backbone frozen")
print("PASS: uncertain gripper subhead excluded")
print("PASS: unapproved adapter frozen")
print("PASS: authorized auxiliary parameters =", approved_count)
print("PASS: optimizer membership matches allowlist")

print("\nNEGATIVE ISOLATION TESTS")

backbone.weight.requires_grad_(True)

reject(
    "accidental backbone unfreeze",
    lambda: validate_isolation(backbone, head, adapter, False)
)

backbone.weight.requires_grad_(False)

rogue_optimizer = torch.optim.AdamW(
    list(approved.values()) + [backbone.weight], lr=0.0001
)

reject(
    "frozen backbone inside optimizer",
    lambda: validate_optimizer(rogue_optimizer, approved)
)

gripper_optimizer = torch.optim.AdamW(
    list(approved.values()) + [head.u_gripper_head.weight],
    lr=0.0001
)

reject(
    "unsupported gripper subhead inside optimizer",
    lambda: validate_optimizer(gripper_optimizer, approved)
)

adapter_optimizer = torch.optim.AdamW(
    list(approved.values()) + [adapter.projector[-1].weight],
    lr=0.0001
)

reject(
    "unapproved adapter inside optimizer",
    lambda: validate_optimizer(adapter_optimizer, approved)
)

missing_optimizer = torch.optim.AdamW(
    list(approved.values())[:-1], lr=0.0001
)

reject(
    "missing approved parameter",
    lambda: validate_optimizer(missing_optimizer, approved)
)

alias_backbone = nn.Linear(960, 9)
alias_backbone.weight = head.q_head.weight

reject(
    "shared backbone/head parameter",
    lambda: configure_isolation(
        alias_backbone, head, adapter, False
    )
)

storage_alias_backbone = nn.Linear(960, 9)
storage_alias_backbone.weight = nn.Parameter(
    head.q_head.weight.detach()
)

reject(
    "shared backbone/head parameter storage",
    lambda: configure_isolation(
        storage_alias_backbone, head, adapter, False
    )
)

print("\nADAPTER-CANDIDATE OWNERSHIP TEST")

candidate = configure_isolation(
    backbone, head, adapter, include_adapter=True
)

candidate_count = count(candidate.values())

require(
    candidate_count == approved_count + adapter_total,
    "Candidate parameter count mismatch"
)

candidate_optimizer = torch.optim.AdamW(
    list(candidate.values()), lr=0.0001
)

validate_optimizer(candidate_optimizer, candidate)

print("PASS: diagnostic adapter parameter ownership")
print("Candidate trainable parameters:", candidate_count)
print("NOTE: candidate mode is NOT authorized for real training")

require(
    all(p.grad is None for p in backbone.parameters()),
    "Unexpected backbone gradients"
)

require(
    all(p.grad is None for p in head.parameters()),
    "Unexpected head gradients"
)

require(
    all(p.grad is None for p in adapter.parameters()),
    "Unexpected adapter gradients"
)

result = {
    "day": 23,
    "block": 2,
    "starting_commit": head_commit,
    "g5_status": "UNVERIFIED",
    "training_readiness": False,
    "reasoning_head_total": head_total,
    "masked_gripper_parameters": gripper_total,
    "auxiliary_only_allowed_parameters": approved_count,
    "historical_prototype_adapter_parameters": adapter_total,
    "diagnostic_candidate_parameters": candidate_count,
    "negative_tests_passed": 7,
    "real_backbone_used_in_this_preflight": False,
    "optimizer_step_executed": False,
    "native_action_loss_gradient_verified": False,
}

out = ROOT / "outputs/day23/02_g5_isolation_preflight.json"
out.parent.mkdir(parents=True, exist_ok=True)

out.write_text(
    json.dumps(result, indent=2) + "\n",
    encoding="utf-8"
)

print("\n" + "=" * 72)
print("BLOCK 2 ISOLATION PREFLIGHT COMPLETE")
print("=" * 72)
print("Negative tests passed: 7")
print("Evidence:", out.relative_to(ROOT))
print("Optimizer step: NONE")
print("Training: NONE")
print("G5: UNVERIFIED")
