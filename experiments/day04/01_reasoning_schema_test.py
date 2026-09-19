"""
Day 4 - Structured Reasoning Schema Test
"""

import json
import sys
from pathlib import Path


PROJECT_ROOT = (
    Path.home()
    / "msc_thesis"
    / "project"
)

sys.path.insert(
    0,
    str(PROJECT_ROOT),
)


from src.causal.reasoning_schema import (
    ReasoningState,
    make_task0_approach_reasoning,
)


OUTPUT_PATH = (
    PROJECT_ROOT
    / "outputs/day04/reasoning_schema.json"
)


print("=" * 80)
print("DAY 4 - STRUCTURED REASONING SCHEMA")
print("=" * 80)


reasoning = (
    make_task0_approach_reasoning()
)


print("\nStructured reasoning:")
print(reasoning)


print("\nControlled textual representation:")
print(reasoning.to_text())


print("\nDictionary representation:")
print(
    json.dumps(
        reasoning.to_dict(),
        indent=2,
    )
)


with open(
    OUTPUT_PATH,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        reasoning.to_dict(),
        f,
        indent=2,
    )


print("\nSaved:")
print(OUTPUT_PATH)


print("\n" + "=" * 80)
print("REASONING SCHEMA TEST COMPLETE")
print("=" * 80)
