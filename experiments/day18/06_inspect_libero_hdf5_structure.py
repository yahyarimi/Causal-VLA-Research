from pathlib import Path
import json
import h5py

ROOT = (
    Path.home()
    / "msc_thesis/data/libero/datasets/libero_spatial"
)

OUT = Path(
    "outputs/day18/06_libero_hdf5_structure.json"
)

files = sorted(ROOT.glob("*.hdf5"))

assert len(files) == 10

results = []

print("=" * 72)
print("DAY 18 BLOCK 2 — LIBERO HDF5 STRUCTURAL AUDIT")
print("=" * 72)

def describe_group(group, prefix="", depth=0, max_depth=4):
    rows = []

    if depth > max_depth:
        return rows

    for key in sorted(group.keys()):
        obj = group[key]
        path = f"{prefix}/{key}"

        if isinstance(obj, h5py.Dataset):
            rows.append({
                "path": path,
                "type": "dataset",
                "shape": list(obj.shape),
                "dtype": str(obj.dtype),
            })

        elif isinstance(obj, h5py.Group):
            rows.append({
                "path": path,
                "type": "group",
                "shape": None,
                "dtype": None,
            })

            rows.extend(
                describe_group(
                    obj,
                    prefix=path,
                    depth=depth + 1,
                    max_depth=max_depth,
                )
            )

    return rows

for file in files:
    print()
    print("FILE:", file.name)

    with h5py.File(file, "r") as f:
        top_keys = sorted(f.keys())

        print("Top-level keys:", top_keys)

        structure = describe_group(f)

        for item in structure[:80]:
            if item["type"] == "dataset":
                print(
                    " DATASET",
                    item["path"],
                    "shape=",
                    item["shape"],
                    "dtype=",
                    item["dtype"],
                )
            else:
                print(
                    " GROUP  ",
                    item["path"]
                )

        if len(structure) > 80:
            print(
                f"... {len(structure)-80} additional entries omitted from console"
            )

        results.append({
            "file": file.name,
            "size_bytes": file.stat().st_size,
            "top_level_keys": top_keys,
            "structure": structure,
            "root_attributes": {
                str(k): str(v)
                for k, v in f.attrs.items()
            },
        })

OUT.parent.mkdir(parents=True, exist_ok=True)

OUT.write_text(
    json.dumps(
        {
            "schema_version":
                "day18_block2_libero_hdf5_structure_v1",
            "scheduled_research_date":
                "2026-10-03",
            "actual_catchup_execution_date":
                "2026-10-07",
            "file_count": len(results),
            "files": results,
            "activity": {
                "package_installs": 1,
                "model_inferences": 0,
                "training_steps": 0,
                "simulator_actions": 0,
            },
        },
        indent=2,
        sort_keys=True,
    ) + "\n"
)

print()
print("PASS: 10/10 HDF5 files opened successfully")
print("PASS: dataset/group structure inspected")
print("PASS: no model inference/training/simulation")
print("DAY 18 BLOCK 2 HDF5 STRUCTURAL AUDIT: PASS")
