"""
Day 6 - OpenVLA Integration Preflight

Goals
-----
1. Verify the exact OpenVLA source revision being used.
2. Inspect the source-level APIs needed by our policy adapter.
3. Record local CUDA / GPU / package information.
4. Confirm whether any OpenVLA checkpoint is already present locally.

IMPORTANT
---------
This script does NOT load OpenVLA-7B.
It is safe to run on the local laptop.
"""

import ast
import importlib.metadata
import shutil
import subprocess
from pathlib import Path

import torch


# ==============================================================
# Paths
# ==============================================================

HOME = Path.home()

PROJECT_ROOT = (
    HOME
    / "msc_thesis"
    / "project"
)

OPENVLA_ROOT = (
    HOME
    / "msc_thesis"
    / "third_party"
    / "openvla"
)

CHECKPOINT_ROOT = (
    HOME
    / "msc_thesis"
    / "checkpoints"
)


# ==============================================================
# Utility functions
# ==============================================================

def get_git_commit(repo_path):
    """
    Return full and short Git commit hashes.
    """

    full = subprocess.check_output(
        [
            "git",
            "-C",
            str(repo_path),
            "rev-parse",
            "HEAD",
        ],
        text=True,
    ).strip()

    short = full[:7]

    return full, short


def get_package_version(name):
    """
    Read an installed Python package version without importing
    the package itself.
    """

    try:
        return importlib.metadata.version(name)

    except importlib.metadata.PackageNotFoundError:
        return "NOT INSTALLED"


def format_signature(node):
    """
    Produce readable function/method signature from Python AST.
    """

    args = []

    positional = (
        list(node.args.posonlyargs)
        +
        list(node.args.args)
    )

    total_defaults = len(
        node.args.defaults
    )

    default_start = (
        len(positional)
        - total_defaults
    )

    for index, arg in enumerate(positional):

        name = arg.arg

        if index >= default_start:

            default = (
                node.args.defaults[
                    index - default_start
                ]
            )

            try:
                default_text = (
                    ast.unparse(default)
                )

            except Exception:
                default_text = "..."

            name = (
                f"{name}={default_text}"
            )

        args.append(name)


    if node.args.vararg is not None:

        args.append(
            f"*{node.args.vararg.arg}"
        )


    if node.args.kwonlyargs:

        if node.args.vararg is None:
            args.append("*")

        for kwarg, default in zip(
            node.args.kwonlyargs,
            node.args.kw_defaults,
        ):

            name = kwarg.arg

            if default is not None:

                try:
                    default_text = (
                        ast.unparse(default)
                    )

                except Exception:
                    default_text = "..."

                name = (
                    f"{name}={default_text}"
                )

            args.append(name)


    if node.args.kwarg is not None:

        args.append(
            f"**{node.args.kwarg.arg}"
        )


    return (
        f"{node.name}"
        f"({', '.join(args)})"
    )


def inspect_python_file(
    path,
    target_names,
):
    """
    Locate target functions/methods and print their line numbers
    and exact source-level signatures.
    """

    print("\n" + "=" * 80)

    print(
        "SOURCE FILE:"
    )

    print(
        path.relative_to(
            OPENVLA_ROOT
        )
    )

    print("=" * 80)


    if not path.exists():

        print("FILE NOT FOUND")

        return


    source = path.read_text(
        encoding="utf-8"
    )

    tree = ast.parse(
        source
    )


    found = []


    class Visitor(
        ast.NodeVisitor
    ):

        def __init__(self):
            self.class_stack = []


        def visit_ClassDef(
            self,
            node,
        ):

            self.class_stack.append(
                node.name
            )

            self.generic_visit(
                node
            )

            self.class_stack.pop()


        def visit_FunctionDef(
            self,
            node,
        ):

            if (
                node.name
                in target_names
            ):

                if self.class_stack:

                    qualified = (
                        ".".join(
                            self.class_stack
                            + [node.name]
                        )
                    )

                else:

                    qualified = (
                        node.name
                    )


                found.append(
                    (
                        node.lineno,
                        qualified,
                        format_signature(
                            node
                        ),
                    )
                )


            self.generic_visit(
                node
            )


        def visit_AsyncFunctionDef(
            self,
            node,
        ):

            self.visit_FunctionDef(
                node
            )


    visitor = Visitor()

    visitor.visit(
        tree
    )


    if not found:

        print(
            "No requested symbols found."
        )

        return


    for (
        line_number,
        qualified,
        signature,
    ) in sorted(found):

        print(
            f"line {line_number:4d} | "
            f"{qualified}"
        )

        print(
            f"            {signature}"
        )


def gib(value):
    return (
        value
        / (1024 ** 3)
    )


# ==============================================================
# Start report
# ==============================================================

print("=" * 80)
print("DAY 6 - OPENVLA BASELINE INTEGRATION PREFLIGHT")
print("=" * 80)


# ==============================================================
# Git revisions
# ==============================================================

openvla_full, openvla_short = (
    get_git_commit(
        OPENVLA_ROOT
    )
)


project_full, project_short = (
    get_git_commit(
        PROJECT_ROOT
    )
)


print("\nRepository revisions")
print("-" * 80)

print(
    "OpenVLA full commit :",
    openvla_full,
)

print(
    "OpenVLA short commit:",
    openvla_short,
)

print(
    "Project full commit :",
    project_full,
)

print(
    "Project short commit:",
    project_short,
)


# ==============================================================
# Python packages
# ==============================================================

print("\nPython package versions")
print("-" * 80)


packages = [
    "torch",
    "torchvision",
    "transformers",
    "tokenizers",
    "numpy",
    "tensorflow",
    "robosuite",
    "mujoco",
]


for package in packages:

    print(
        f"{package:15s}: "
        f"{get_package_version(package)}"
    )


# ==============================================================
# CUDA / GPU
# ==============================================================

print("\nCUDA / GPU")
print("-" * 80)


print(
    "torch CUDA available:",
    torch.cuda.is_available(),
)


print(
    "torch CUDA build:",
    torch.version.cuda,
)


if torch.cuda.is_available():

    device_index = (
        torch.cuda.current_device()
    )

    properties = (
        torch.cuda.get_device_properties(
            device_index
        )
    )

    print(
        "GPU index:",
        device_index,
    )

    print(
        "GPU name:",
        properties.name,
    )

    print(
        "GPU VRAM GiB:",
        round(
            gib(
                properties.total_memory
            ),
            3,
        ),
    )


    if hasattr(
        torch.cuda,
        "is_bf16_supported",
    ):

        print(
            "BF16 supported:",
            torch.cuda.is_bf16_supported(),
        )


else:

    print(
        "No CUDA device visible "
        "to PyTorch."
    )


# ==============================================================
# Disk
# ==============================================================

disk = shutil.disk_usage(
    PROJECT_ROOT
)


print("\nDisk")
print("-" * 80)

print(
    "Project filesystem free GiB:",
    round(
        gib(
            disk.free
        ),
        2,
    ),
)


# ==============================================================
# Checkpoint directory
# ==============================================================

print("\nCheckpoint directory")
print("-" * 80)

print(
    "Path:",
    CHECKPOINT_ROOT,
)


if not CHECKPOINT_ROOT.exists():

    print(
        "Checkpoint directory "
        "does not exist."
    )

else:

    entries = sorted(
        CHECKPOINT_ROOT.iterdir()
    )


    print(
        "Top-level entries:",
        len(entries),
    )


    for entry in entries[:20]:

        print(
            " ",
            entry.name,
        )


# ==============================================================
# Exact pinned source API
# ==============================================================

source_targets = [
    (
        OPENVLA_ROOT
        / "experiments/robot/openvla_utils.py",

        {
            "get_vla_action",
            "get_processor",
            "get_model",
            "get_vla",
        },
    ),

    (
        OPENVLA_ROOT
        / "experiments/robot/robot_utils.py",

        {
            "get_action",
            "normalize_gripper_action",
            "invert_gripper_action",
        },
    ),

    (
        OPENVLA_ROOT
        / "experiments/robot/libero/libero_utils.py",

        {
            "get_libero_image",
            "get_libero_env",
            "get_libero_dummy_action",
            "crop_and_resize",
        },
    ),

    (
        OPENVLA_ROOT
        / "prismatic/extern/hf/modeling_prismatic.py",

        {
            "predict_action",
            "get_action_dim",
        },
    ),

    (
        OPENVLA_ROOT
        / "prismatic/vla/action_tokenizer.py",

        {
            "tokenize_action",
            "decode_token_ids_to_actions",
        },
    ),
]


for path, names in source_targets:

    inspect_python_file(
        path,
        names,
    )


# ==============================================================
# Source-file existence
# ==============================================================

print("\n" + "=" * 80)
print("CRITICAL SOURCE FILE CHECK")
print("=" * 80)


for path, _ in source_targets:

    print(
        path.relative_to(
            OPENVLA_ROOT
        ),
        "->",
        path.exists(),
    )


# ==============================================================
# Final note
# ==============================================================

print("\n" + "=" * 80)

print(
    "PREFLIGHT COMPLETE"
)

print(
    "No OpenVLA model weights were loaded."
)

print("=" * 80)
