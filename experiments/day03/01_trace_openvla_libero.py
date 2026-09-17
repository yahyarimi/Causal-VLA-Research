"""
Day 3 - Trace OpenVLA -> LIBERO Evaluation Pipeline

This script documents the important source locations in the
installed OpenVLA repository without loading the 7B model.
"""

from pathlib import Path
import subprocess


OPENVLA_ROOT = (
    Path.home()
    / "msc_thesis"
    / "third_party"
    / "openvla"
)


FILES = {
    "LIBERO evaluation loop":
        "experiments/robot/libero/run_libero_eval.py",

    "LIBERO preprocessing":
        "experiments/robot/libero/libero_utils.py",

    "Generic robot action utilities":
        "experiments/robot/robot_utils.py",

    "OpenVLA inference utilities":
        "experiments/robot/openvla_utils.py",

    "HF OpenVLA action prediction":
        "prismatic/extern/hf/modeling_prismatic.py",

    "Action tokenizer":
        "prismatic/vla/action_tokenizer.py",

    "RLDS normalization":
        "prismatic/vla/datasets/rlds/utils/data_utils.py",
}


PATTERNS = [
    "get_libero_image",
    "get_action",
    "get_vla_action",
    "predict_action",
    "normalize_gripper_action",
    "invert_gripper_action",
    "env.step",
    "BOUNDS_Q99",
]


print("=" * 80)
print("DAY 3 - OPENVLA -> LIBERO SOURCE TRACE")
print("=" * 80)


commit = subprocess.check_output(
    [
        "git",
        "-C",
        str(OPENVLA_ROOT),
        "rev-parse",
        "HEAD",
    ],
    text=True,
).strip()


print("\nOpenVLA repository:")
print(OPENVLA_ROOT)

print("\nOpenVLA commit:")
print(commit)


print("\nRelevant source files")
print("-" * 80)

for description, relative_path in FILES.items():

    path = OPENVLA_ROOT / relative_path

    print(
        f"{description:32s} "
        f"{relative_path}"
    )

    print(
        f"{'':32s} "
        f"exists={path.exists()}"
    )


print("\nCritical symbols")
print("-" * 80)

for pattern in PATTERNS:

    result = subprocess.run(
        [
            "grep",
            "-RIn",
            "--exclude-dir=.git",
            pattern,
            str(OPENVLA_ROOT / "experiments"),
            str(OPENVLA_ROOT / "prismatic"),
        ],
        capture_output=True,
        text=True,
    )

    matches = result.stdout.splitlines()

    print(f"\n[{pattern}]")

    for line in matches[:10]:
        print(line)


print("\n" + "=" * 80)

print(
    "Pipeline:\n"
    "LIBERO observation\n"
    " -> get_libero_image()\n"
    " -> get_action()\n"
    " -> get_vla_action()\n"
    " -> processor(prompt, image)\n"
    " -> predict_action()\n"
    " -> token decoding\n"
    " -> action unnormalization\n"
    " -> gripper conversion\n"
    " -> env.step(action)"
)

print("=" * 80)
