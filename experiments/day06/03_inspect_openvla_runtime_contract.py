"""
Day 6 - Inspect Exact OpenVLA Runtime Configuration Contract

Purpose
-------
Discover, from the pinned OpenVLA source itself:

1. Which cfg.* attributes are accessed by:
   - get_vla()
   - get_processor()
   - get_action()

2. Which configuration/dataclass fields are defined by the official
   LIBERO evaluation script.

3. The relevant default values in that script.

No checkpoint is downloaded or loaded.
"""

import ast
import subprocess
from pathlib import Path


HOME = Path.home()

OPENVLA_ROOT = (
    HOME
    / "msc_thesis"
    / "third_party"
    / "openvla"
)


OPENVLA_UTILS = (
    OPENVLA_ROOT
    / "experiments/robot/openvla_utils.py"
)

ROBOT_UTILS = (
    OPENVLA_ROOT
    / "experiments/robot/robot_utils.py"
)

LIBERO_EVAL = (
    OPENVLA_ROOT
    / "experiments/robot/libero/run_libero_eval.py"
)


# ==============================================================
# Helpers
# ==============================================================

def source_text(path):
    return path.read_text(
        encoding="utf-8"
    )


def extract_cfg_attributes(
    path,
    function_names,
):
    """
    Find cfg.<attribute> references inside selected functions.
    """

    source = source_text(path)

    tree = ast.parse(source)

    results = {}


    for node in ast.walk(tree):

        if not isinstance(
            node,
            (
                ast.FunctionDef,
                ast.AsyncFunctionDef,
            ),
        ):
            continue


        if node.name not in function_names:
            continue


        attrs = set()


        for child in ast.walk(node):

            if (
                isinstance(
                    child,
                    ast.Attribute,
                )
                and
                isinstance(
                    child.value,
                    ast.Name,
                )
                and
                child.value.id == "cfg"
            ):

                attrs.add(
                    child.attr
                )


        results[
            node.name
        ] = {
            "line":
                node.lineno,

            "attributes":
                sorted(attrs),
        }


    return results


def find_config_classes(path):
    """
    Print class fields/defaults from classes defined in the official
    LIBERO evaluation script.

    This does not assume a particular config class name.
    """

    source = source_text(path)

    tree = ast.parse(source)

    classes = []


    for node in tree.body:

        if not isinstance(
            node,
            ast.ClassDef,
        ):
            continue


        fields = []


        for statement in node.body:

            # Typed class field:
            #
            # checkpoint: str = "..."
            if isinstance(
                statement,
                ast.AnnAssign,
            ):

                if isinstance(
                    statement.target,
                    ast.Name,
                ):

                    field_name = (
                        statement.target.id
                    )

                    try:
                        annotation = (
                            ast.unparse(
                                statement.annotation
                            )
                        )

                    except Exception:
                        annotation = "..."


                    if (
                        statement.value
                        is not None
                    ):

                        try:
                            default = (
                                ast.unparse(
                                    statement.value
                                )
                            )

                        except Exception:
                            default = "..."

                    else:
                        default = "<required>"


                    fields.append(
                        (
                            field_name,
                            annotation,
                            default,
                            statement.lineno,
                        )
                    )


            # Untyped class assignment.
            elif isinstance(
                statement,
                ast.Assign,
            ):

                for target in (
                    statement.targets
                ):

                    if isinstance(
                        target,
                        ast.Name,
                    ):

                        try:
                            default = (
                                ast.unparse(
                                    statement.value
                                )
                            )

                        except Exception:
                            default = "..."


                        fields.append(
                            (
                                target.id,
                                "<untyped>",
                                default,
                                statement.lineno,
                            )
                        )


        if fields:

            classes.append(
                {
                    "name":
                        node.name,

                    "line":
                        node.lineno,

                    "fields":
                        fields,
                }
            )


    return classes


def print_function_source(
    path,
    target_name,
):
    """
    Print the complete source of one top-level function.
    """

    source = source_text(path)

    tree = ast.parse(source)

    lines = source.splitlines()


    for node in tree.body:

        if (
            isinstance(
                node,
                (
                    ast.FunctionDef,
                    ast.AsyncFunctionDef,
                ),
            )
            and
            node.name == target_name
        ):

            end = getattr(
                node,
                "end_lineno",
                node.lineno,
            )

            print(
                f"\n{path.relative_to(OPENVLA_ROOT)}"
                f" :: {target_name}"
            )

            print("-" * 80)

            for line_number in range(
                node.lineno,
                end + 1,
            ):

                print(
                    f"{line_number:4d}: "
                    f"{lines[line_number - 1]}"
                )

            return


    print(
        f"{target_name} not found in {path}"
    )


# ==============================================================
# Header
# ==============================================================

print("=" * 80)
print("DAY 6 - OPENVLA RUNTIME CONTRACT AUDIT")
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


print("\nOpenVLA commit:")
print(commit)


# ==============================================================
# cfg.* references
# ==============================================================

print("\n" + "=" * 80)
print("CFG ATTRIBUTES USED BY OPENVLA UTILITIES")
print("=" * 80)


audit_targets = [
    (
        OPENVLA_UTILS,
        {
            "get_vla",
            "get_processor",
            "get_vla_action",
        },
    ),

    (
        ROBOT_UTILS,
        {
            "get_action",
        },
    ),
]


all_required_attributes = set()


for path, names in audit_targets:

    print(
        "\nSource:",
        path.relative_to(
            OPENVLA_ROOT
        ),
    )

    results = (
        extract_cfg_attributes(
            path,
            names,
        )
    )


    for function_name in sorted(
        results
    ):

        info = results[
            function_name
        ]

        print(
            f"\n{function_name} "
            f"(line {info['line']})"
        )

        if info["attributes"]:

            for attribute in (
                info["attributes"]
            ):

                print(
                    "  cfg."
                    + attribute
                )

                all_required_attributes.add(
                    attribute
                )

        else:

            print(
                "  no direct cfg.* "
                "references"
            )


print(
    "\nCombined cfg attributes:"
)

for attribute in sorted(
    all_required_attributes
):

    print(
        "  ",
        attribute,
    )


# ==============================================================
# Official evaluation configuration classes
# ==============================================================

print("\n" + "=" * 80)
print("CONFIG CLASSES IN OFFICIAL LIBERO EVALUATION")
print("=" * 80)


classes = find_config_classes(
    LIBERO_EVAL
)


if not classes:

    print(
        "No class-level configuration "
        "fields detected."
    )


for class_info in classes:

    print(
        f"\nClass "
        f"{class_info['name']} "
        f"(line {class_info['line']})"
    )

    print("-" * 80)


    for (
        name,
        annotation,
        default,
        line,
    ) in class_info[
        "fields"
    ]:

        print(
            f"line {line:4d} | "
            f"{name}"
        )

        print(
            f"            type    = "
            f"{annotation}"
        )

        print(
            f"            default = "
            f"{default}"
        )


# ==============================================================
# Print important actual function bodies
# ==============================================================

print("\n" + "=" * 80)
print("EXACT FUNCTION IMPLEMENTATIONS")
print("=" * 80)


for path, name in [
    (
        OPENVLA_UTILS,
        "get_vla",
    ),

    (
        OPENVLA_UTILS,
        "get_processor",
    ),

    (
        ROBOT_UTILS,
        "get_action",
    ),
]:

    print_function_source(
        path,
        name,
    )


# ==============================================================
# Completion
# ==============================================================

print("\n" + "=" * 80)
print("RUNTIME CONTRACT AUDIT COMPLETE")
print("No checkpoint was loaded.")
print("=" * 80)
