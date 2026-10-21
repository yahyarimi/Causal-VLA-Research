from pathlib import Path
from dataclasses import asdict
import hashlib
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
from src.causal_vla.reasoning_loss import (
    FiveFieldReasoningHead,
    ReasoningHeadSizes,
)

def git(*args):
    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
        text=True
    ).strip()

def verify(condition, message):
    if not condition:
        raise RuntimeError(message)

print("=" * 70)
print("DAY 23 BLOCK 1 — G5 AUDIT AND GIT CLOSURE")
print("=" * 70)

verify(git("branch", "--show-current") == "main", "Wrong branch")
verify(git("rev-parse", "--short", "HEAD") == "25f30c6",
       "Unexpected HEAD")
verify(git("rev-parse", "--short", "origin/main") == "25f30c6",
       "Unexpected remote-tracking baseline")
verify(git("config", "user.email") == "yahyarimi01@gmail.com",
       "Incorrect Git email")

contract_path = ROOT / (
    "outputs/day22/03_reasoning_loss_integration_contract.json"
)
verify(contract_path.is_file(), "Missing verified G4 contract")

contract = json.loads(contract_path.read_text())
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

torch.manual_seed(2301)
head = FiveFieldReasoningHead(hidden_size=960, sizes=sizes)

records = []
for name, p in head.named_parameters():
    verify(p.grad is None, "Unexpected gradient: " + name)
    records.append({
        "name": name,
        "shape": list(p.shape),
        "count": p.numel(),
        "requires_grad": p.requires_grad,
    })

total = sum(x["count"] for x in records)
trainable = sum(x["count"] for x in records if x["requires_grad"])
frozen = total - trainable

verify(total == 47089, "Incorrect total count")
verify(trainable == 47089, "Incorrect trainable count")
verify(frozen == 0, "Incorrect frozen count")

sources = {
    "reasoning_head": ROOT / "src/causal_vla/reasoning_loss.py",
    "learned_adapter": ROOT / "src/reasoning/learned_state_adapter.py",
    "g4_real_forward": ROOT / (
        "experiments/day22/09_real_smolvla_native_reasoning_forward.py"
    ),
    "g4_contract": contract_path,
}

for name, path in sources.items():
    verify(path.is_file(), "Missing source: " + name)

g4_text = sources["g4_real_forward"].read_text()
verify(
    "for parameter in policy.parameters():" in g4_text
    and "parameter.requires_grad_(False)" in g4_text,
    "Expected G4 freeze code not found",
)

evidence = {
    "day": 23,
    "block": 1,
    "starting_commit": "25f30c6",
    "gate": "G5",
    "gate_status": "UNVERIFIED",
    "training_readiness": False,
    "reasoning_fields": ["q", "e", "rho", "u", "g"],
    "vocabulary_sizes": asdict(sizes),
    "reasoning_head": {
        "hidden_size": 960,
        "total_parameters": total,
        "trainable_parameters": trainable,
        "frozen_parameters": frozen,
        "parameters": records,
    },
    "pretrained_backbone": {
        "g4_freeze_code_present": True,
        "loaded_during_block1": False,
        "parameter_count_verified": False,
        "g5_isolation_verified": False,
    },
    "learned_adapter": {
        "source_present": True,
        "instantiated_during_block1": False,
        "parameter_count_verified": False,
        "native_action_gradient_path_verified": False,
    },
    "source_sha256": {
        name: hashlib.sha256(path.read_bytes()).hexdigest()
        for name, path in sources.items()
    },
    "safety": {
        "optimizer_created": False,
        "optimizer_step": False,
        "backward_pass": False,
        "training": False,
    },
}

json_path = ROOT / (
    "outputs/day23/01_block1_g5_parameter_inventory.json"
)
note_path = ROOT / "notes/day23_block1_g5_parameter_inventory.md"

json_path.write_text(
    json.dumps(evidence, indent=2) + "\n",
    encoding="utf-8",
)

note = f"""# Day 23 — Block 1: G5 Parameter Inventory

Starting commit: `25f30c6`

## Verified research baseline

- Five semantic fields: `(q, e, rho, u, g)`
- Gripper intention remains inside `u`
- Eight internal reasoning prediction subheads
- Hidden dimension: 960
- Reasoning-head parameters: {total:,}
- Trainable reasoning-head parameters: {trainable:,}
- Frozen reasoning-head parameters: {frozen:,}

## Existing architecture

The Day 22 G4 source contains explicit pretrained SmolVLA
parameter freezing and a verified real native-loss forward.

The reasoning head receives the genuine contextualized
SmolVLA prefix in the G4 experiment.

The existing learned state adapter is a separate prototype.
Its connection to the native action-loss computation graph
has not been established.

## Scientific limitations

This Block 1 audit did not load pretrained SmolVLA.
Therefore, its actual parameter count remains unverified.

The adapter parameter count and optimizer membership also
remain unverified.

G2 remains limited to the 10 approved reference annotations.
Uncertain gripper labels remain masked.
Episode-level splits must remain unchanged.

No pretrained parameter updates, optimizer steps, learned
training, or simulator actions occurred.

## Next research block

Day 23 Block 2 will investigate backbone parameter counts,
explicit freezing, parameter allowlisting, and optimizer
membership safeguards.

## Gate decision

**G5: UNVERIFIED**

**Training readiness: FALSE**
"""

note_path.write_text(note, encoding="utf-8")

print("PASS: Git author email verified")
print("PASS: Day 22 baseline verified")
print("PASS: reasoning schema preserved")
print("PASS: parameter total =", total)
print("PASS: trainable parameters =", trainable)
print("PASS: frozen parameters =", frozen)
print("PASS: JSON evidence saved")
print("PASS: research note saved")
print("PASS: no optimizer or training")
print("G5 remains UNVERIFIED")
print("BLOCK 1 AUDIT COMPLETE")
