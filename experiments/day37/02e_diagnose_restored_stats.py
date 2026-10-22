"""Day 37 Block 2E: diagnose restored processor statistics types."""

from pathlib import Path
from datetime import datetime
import json
import os
import subprocess

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = ROOT.parent / "checkpoints/smolvla_libero"
BACKBONE = ROOT.parent / "checkpoints/smolvlm_backbone_assets"
OUTPUT = ROOT / "outputs/day37/02e_restored_stats_diagnostic.json"

EXPECTED_UNTRACKED = {
    "experiments/day37/02_trace_normalization_statistics.py",
    "experiments/day37/02b_inspect_checkpoint_processor_assets.py",
    "experiments/day37/02c_test_checkpoint_statistics.py",
    "experiments/day37/02d_restore_saved_processors.py",
    "experiments/day37/02e_diagnose_restored_stats.py",
    "outputs/day37/02_normalization_statistics_trace.json",
    "outputs/day37/02b_checkpoint_processor_assets.json",
    "outputs/day37/02c_checkpoint_statistics_execution.json",
    "outputs/day37/02d_saved_processor_restoration.json",
}


def git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=ROOT, text=True
    ).strip()


def untracked():
    lines = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=ROOT, text=True
    ).splitlines()
    return set(lines)


print("=" * 68)
print("DAY 37 BLOCK 2E — RESTORED STATISTICS TYPE DIAGNOSTIC")
print("=" * 68)

assert git("rev-parse", "--short", "HEAD") == "a869145"
assert git("branch", "--show-current") == "main"
assert git("rev-parse", "HEAD") == git("rev-parse", "origin/main")
assert untracked() == {"?? " + x for x in EXPECTED_UNTRACKED}
assert not OUTPUT.exists()

previous = json.loads(
    (ROOT / "outputs/day37/02d_saved_processor_restoration.json")
    .read_text(encoding="utf-8")
)

assert previous["status"] == "SERIALIZED_PROCESSOR_RESTORATION_RECORDED"
assert previous["runtime_result"]["preprocessor_restored"] is True
assert previous["runtime_result"]["postprocessor_restored"] is True
assert previous["runtime_result"]["saved_statistics_verified"] is False
assert previous["optimizer_steps"] == 0
assert previous["adapter_conditioning_authorized"] is False

print("PASS: Git baseline and exact file scope verified")
print("PASS: previous restoration failure reproduced in evidence")

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TOKENIZERS_PARALLELISM"] = "false"

result = {
    "status": "DIAGNOSTIC_STARTED",
    "checkpoint_model_weights_loaded": False,
    "policy_inference_executed": False,
    "robot_actions_executed": False,
    "optimizer_steps": 0,
    "adapter_conditioning_authorized": False,
    "statistics": {},
}

try:
    import torch
    from safetensors.torch import load_file
    from lerobot.processor import DataProcessorPipeline

    pre = DataProcessorPipeline.from_pretrained(
        str(CHECKPOINT),
        config_filename="policy_preprocessor.json",
        local_files_only=True,
        overrides={
            "device_processor": {"device": "cpu"},
            "tokenizer_processor": {
                "tokenizer_name": str(BACKBONE)
            },
        },
    )

    post = DataProcessorPipeline.from_pretrained(
        str(CHECKPOINT),
        config_filename="policy_postprocessor.json",
        local_files_only=True,
        overrides={
            "device_processor": {"device": "cpu"},
        },
    )

    saved = load_file(
        str(
            CHECKPOINT /
            "policy_preprocessor_step_5_normalizer_processor.safetensors"
        ),
        device="cpu",
    )

    result["restored_preprocessor_stages"] = [
        type(step).__name__ for step in pre.steps
    ]
    result["restored_postprocessor_stages"] = [
        type(step).__name__ for step in post.steps
    ]

    expected_names = [
        "observation.state.mean",
        "observation.state.std",
        "action.mean",
        "action.std",
    ]

    for label, pipeline, step_type in [
        ("preprocessor", pre, "NormalizerProcessorStep"),
        ("postprocessor", post, "UnnormalizerProcessorStep"),
    ]:
        matching = [
            step for step in pipeline.steps
            if type(step).__name__ == step_type
        ]

        assert len(matching) == 1

        stats = getattr(matching[0], "stats", None)

        print()
        print(label.upper(), "statistics container:")
        print("  Type:", type(stats).__name__)

        if isinstance(stats, dict):
            print("  Feature keys:", sorted(map(str, stats)))

        entries = {}

        for name in expected_names:
            feature, quantity = name.rsplit(".", 1)

            try:
                raw = stats[feature][quantity]

                info = {
                    "type": type(raw).__name__,
                    "module": type(raw).__module__,
                    "repr_preview": repr(raw)[:350],
                    "is_torch_tensor": isinstance(raw, torch.Tensor),
                }

                # Convert a copy only for numerical inspection.
                converted = torch.as_tensor(
                    raw, dtype=torch.float32, device="cpu"
                )
                reference = saved[name]

                info.update({
                    "convertible_to_tensor": True,
                    "shape": list(converted.shape),
                    "reference_shape": list(reference.shape),
                    "finite": bool(torch.isfinite(converted).all()),
                    "exactly_matches_saved": bool(
                        torch.equal(converted, reference)
                    ),
                    "max_abs_difference": (
                        float((converted - reference).abs().max())
                        if converted.shape == reference.shape
                        else None
                    ),
                })

            except Exception as exc:
                info = {
                    "inspection_failed": True,
                    "error_type": type(exc).__name__,
                    "error_message": str(exc)[:400],
                }

            entries[name] = info

            print(" ", name)
            print("   type:", info.get("type"))
            print(
                "   tensor-convertible:",
                info.get("convertible_to_tensor", False)
            )
            print(
                "   matches checkpoint:",
                info.get("exactly_matches_saved")
            )

            if info.get("inspection_failed"):
                print("   error:", info["error_message"])

        result["statistics"][label] = entries

    all_match = all(
        info.get("exactly_matches_saved") is True
        for values in result["statistics"].values()
        for info in values.values()
    )

    result["all_restored_statistics_match_saved_values"] = all_match
    result["status"] = "RESTORED_STATISTICS_TYPE_DIAGNOSTIC_COMPLETED"

except Exception as exc:
    result["status"] = "RESTORED_STATISTICS_TYPE_DIAGNOSTIC_FAILED"
    result["error_type"] = type(exc).__name__
    result["error_message"] = str(exc)[:1000]

print()
print("Diagnostic status:", result["status"])
print(
    "All restored statistics match saved Safetensors:",
    result.get("all_restored_statistics_match_saved_values")
)

if "error_message" in result:
    print("Diagnostic error:", result["error_message"])

evidence = {
    "research_day": 37,
    "block": 2,
    "substep": "restored_statistics_type_diagnostic",
    "baseline_commit": "a869145",
    "execution_recorded_at": datetime.now().astimezone().isoformat(),
    "runtime_result": result,
    "restored_processor_execution_parity_verified": False,
    "original_training_dataset_provenance_verified": False,
    "libero_action_calibration_verified": False,
    "canonical_tokenizer_identity_verified": False,
    "non_oracle_reasoning_generator_verified": False,
    "adapter_conditioning_authorized": False,
    "optimizer_steps": 0,
    "training_performed": False,
    "training_readiness": False,
    "gates": {
        "G5": "UNVERIFIED",
        "G6": "UNVERIFIED",
        "G7": "UNVERIFIED",
    },
}

OUTPUT.write_text(
    json.dumps(evidence, indent=2) + "\n",
    encoding="utf-8",
)

assert untracked() == {
    "?? " + x for x in EXPECTED_UNTRACKED
} | {
    "?? outputs/day37/02e_restored_stats_diagnostic.json"
}

print("PASS: diagnostic evidence saved")
print("PASS: no pretrained policy inference")
print("PASS: no simulator execution or training")
print("PASS: adapter conditioning DENIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")
print("=" * 68)
print("DAY 37 BLOCK 2E DIAGNOSTIC COMPLETE")
print("=" * 68)
