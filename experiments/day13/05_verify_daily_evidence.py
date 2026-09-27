"""September 28 — Independent daily evidence consistency gate."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/day13"


def read_json(name):
    return json.loads(
        (OUT / name).read_text(encoding="utf-8")
    )


registry = read_json("02_protocol_v2_historical_registry.json")
synthetic = read_json("04_learned_adapter_synthetic_test.json")
audit = read_json("05_independent_adapter_audit.json")

assert registry["protocol_version"] == "2.0-historical-registry"
assert len(registry["conditions"]) == 13
assert registry["primary_semantically_validated_lexical_controls"] == 0
assert registry["coherent_coupled_interventions"]["approved_count"] == 0
assert registry["model_inferences"] == 0

print("PASS: historical intervention registry")

for report in (synthetic, audit):
    assert report["actual_smolvla_checkpoint_loaded"] is False
    assert report["actual_smolvla_inferences"] == 0
    assert report["simulator_actions"] == 0

assert synthetic["initial_identity_verified"] is True
assert synthetic["first_adapter_gradient_norm"] > 0
assert synthetic["final_loss"] < synthetic["initial_loss"]
assert synthetic["reasoning_conditioned_output_difference"] > 0
assert synthetic["frozen_base_gradients_absent"] is True
assert synthetic["hook_cleanup_verified"] is True

print("PASS: first synthetic adapter report")

assert audit["first_last_projection_gradient_norm"] > 0
assert audit["later_embedding_gradient_norm"] > 0
assert audit["last_synthetic_loss"] < audit["first_synthetic_loss"]
assert audit["reasoning_response_l2"] > 0
assert audit["base_parameters_unchanged"] is True

adapter_path = ROOT / "src/reasoning/learned_state_adapter.py"

actual_adapter_hash = hashlib.sha256(
    adapter_path.read_bytes()
).hexdigest()

assert actual_adapter_hash == audit["adapter_source_sha256"]

print("PASS: independent adapter audit and source fingerprint")

required_logs = {
    "03_protocol_v2_independent_verification.txt":
        "INDEPENDENT PROTOCOL VERIFICATION: PASS",
    "04_learned_adapter_synthetic_test.txt":
        "LEARNED ADAPTER SYNTHETIC TEST: PASS",
    "05_independent_adapter_audit.txt":
        "INDEPENDENT ADAPTER AUDIT: PASS",
}

for filename, marker in required_logs.items():
    content = (OUT / filename).read_text(encoding="utf-8")
    assert marker in content
    assert "Traceback" not in content
    print("PASS:", filename)

required_documents = {
    "notes/day13_block4_research_consolidation.md":
        "September 29 — Full-checkpoint integration objective",
    "papers/paper1/adapter_methods_addendum_2026-09-28.md":
        "Integration with the actual pretrained SmolVLA checkpoint",
    "reports/daily/2026-09-28.md":
        "## Block 4 — Research Consolidation",
    "notes/day12_midterm_evidence_package.md":
        "## September 28 — Subsequent Research Progress",
    "notes/paper1/claim_evidence_ledger.md":
        "## September 28 — Daily Scientific Consolidation",
}

for relative_path, marker in required_documents.items():
    content = (ROOT / relative_path).read_text(encoding="utf-8")
    assert marker in content
    print("PASS documentation:", relative_path)

print()
print("Historical registry: 13 conditions")
print("Synthetic adapter reports: 2")
print("Actual SmolVLA adapter inferences: 0")
print("Actual adapter training runs: 0")
print("DAILY SCIENTIFIC EVIDENCE GATE: PASS")
