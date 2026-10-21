"""Project-local G5 parameter-isolation safeguards."""

from torch import nn


class IsolationError(RuntimeError):
    pass


ACTIVE_HEADS = frozenset({
    "q_head",
    "e_head",
    "rho_subject_head",
    "rho_relation_head",
    "rho_reference_head",
    "u_arm_head",
    "g_head",
})

ALL_HEADS = ACTIVE_HEADS | {"u_gripper_head"}


def check_cross_module_aliases(backbone, head, adapter):
    seen_ids = {}
    seen_storage = {}

    for owner, module in (
        ("backbone", backbone),
        ("reasoning_head", head),
        ("adapter", adapter),
    ):
        for name, parameter in module.named_parameters():
            previous = seen_ids.get(id(parameter))
            if previous and previous != owner:
                raise IsolationError(
                    f"Shared parameter across {previous} and {owner}: {name}"
                )
            seen_ids[id(parameter)] = owner

            pointer = parameter.untyped_storage().data_ptr()
            if pointer:
                previous = seen_storage.get(pointer)
                if previous and previous != owner:
                    raise IsolationError(
                        f"Shared parameter storage: {previous} and {owner}"
                    )
                seen_storage[pointer] = owner


def validate_isolation(backbone, head, adapter, include_adapter=False):
    check_cross_module_aliases(backbone, head, adapter)

    expected = {}
    actual = {}

    for name, parameter in backbone.named_parameters():
        key = f"backbone.{name}"
        if parameter.requires_grad:
            actual[key] = parameter
        elif parameter.grad is not None:
            raise IsolationError(f"Frozen parameter has gradient: {key}")

    for name, parameter in head.named_parameters():
        key = f"reasoning_head.{name}"
        group = name.split(".")[0]

        if group not in ALL_HEADS:
            raise IsolationError(f"Unknown reasoning parameter: {key}")

        if group in ACTIVE_HEADS:
            expected[key] = parameter

        if parameter.requires_grad:
            actual[key] = parameter
        elif parameter.grad is not None:
            raise IsolationError(f"Frozen parameter has gradient: {key}")

    for name, parameter in adapter.named_parameters():
        key = f"adapter.{name}"

        if include_adapter:
            expected[key] = parameter

        if parameter.requires_grad:
            actual[key] = parameter
        elif parameter.grad is not None:
            raise IsolationError(f"Frozen parameter has gradient: {key}")

    if set(actual) != set(expected):
        raise IsolationError(
            f"Trainable parameter mismatch: "
            f"missing={sorted(set(expected)-set(actual))}, "
            f"extra={sorted(set(actual)-set(expected))}"
        )

    return expected


def configure_isolation(backbone, head, adapter, include_adapter=False):
    # Check ownership before modifying requires_grad flags.
    check_cross_module_aliases(backbone, head, adapter)

    backbone.requires_grad_(False)

    for name, parameter in head.named_parameters():
        group = name.split(".")[0]
        if group not in ALL_HEADS:
            raise IsolationError(f"Unexpected reasoning parameter: {name}")
        parameter.requires_grad_(group in ACTIVE_HEADS)

    # Candidate adapter mode is diagnostic until native integration passes.
    adapter.requires_grad_(bool(include_adapter))

    return validate_isolation(
        backbone, head, adapter, include_adapter
    )


def validate_optimizer(optimizer, approved):
    members = [
        parameter
        for group in optimizer.param_groups
        for parameter in group["params"]
    ]

    ids = [id(parameter) for parameter in members]
    expected = {id(parameter) for parameter in approved.values()}

    if len(ids) != len(set(ids)):
        raise IsolationError("Duplicate optimizer parameters")

    if set(ids) != expected:
        raise IsolationError(
            "Optimizer contains missing or unauthorized parameters"
        )

    if any(not parameter.requires_grad for parameter in members):
        raise IsolationError("Optimizer contains frozen parameters")

    return True
