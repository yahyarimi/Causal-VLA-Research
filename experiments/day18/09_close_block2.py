from pathlib import Path
import json, subprocess, h5py, numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = Path.home()/"msc_thesis/data/libero/datasets/libero_spatial"

PLAN="outputs/day18/05_demo_acquisition_plan.json"
EP="outputs/day18/07_real_episode_audit.json"
SEM="outputs/day18/08_action_semantics_audit.json"
REPORT="reports/datasets/day18_libero_real_demo_inventory.md"
NOTE="notes/day18_block2_real_demo_interpretation.md"
DAILY="reports/daily/2026-10-03_catchup.md"
LEDGER="notes/paper1/claim_evidence_ledger.md"

def req(x,m):
    if not x: raise RuntimeError(m)

def load(p):
    return json.loads(Path(p).read_text())

def git(*a):
    return subprocess.check_output(["git",*a]).decode().strip()

print("="*72)
print("DAY 18 BLOCK 2 — INDEPENDENT REAL-DATA CLOSURE")
print("="*72)

req(git("rev-parse","--short","HEAD")=="4589164","bad HEAD")
req(git("rev-parse","--short","origin/main")=="4589164","bad origin")

plan=load(PLAN)
ep=load(EP)
sem=load(SEM)

req(plan["remote_source"]["repo_revision"]==
    "f13aa24a3da8c43c7225569f28c562979fa0e35a",
    "wrong HF revision")

remote={
    Path(x["path"]).name:x["size_bytes"]
    for x in plan["matching_remote_files"]
}

files=sorted(DATA.glob("*.hdf5"))
req(len(files)==10,"expected 10 HDF5 files")

total_eps=0
total_steps=0
lengths=[]
last=[]
success_rewards=0
success_dones=0

for p in files:
    req(p.name in remote,"unexpected file")
    req(p.stat().st_size==remote[p.name],"size mismatch")

    with h5py.File(p,"r") as f:
        req(list(f.keys())==["data"],"bad top-level layout")
        d=f["data"]

        req(str(d.attrs["num_demos"])=="50","num_demos mismatch")
        req(str(d.attrs["tag"])=="libero-v1","tag mismatch")
        req(str(d.attrs["env_name"])==
            "Libero_Tabletop_Manipulation","env mismatch")
        req("OSC_POSE" in str(d.attrs["env_args"]),"OSC_POSE missing")

        demos=list(d.keys())
        req(len(demos)==50,"expected 50 demos")

        for name in demos:
            g=d[name]
            T=g["actions"].shape[0]

            req(g["actions"].shape==(T,7),"bad action shape")
            req(g["dones"].shape==(T,),"bad done shape")
            req(g["rewards"].shape==(T,),"bad reward shape")

            obs=g["obs"]
            expected={
                "agentview_rgb","eye_in_hand_rgb",
                "ee_ori","ee_pos","ee_states",
                "gripper_states","joint_states"
            }
            req(expected <= set(obs.keys()),"missing obs")

            for k in expected:
                req(obs[k].shape[0]==T,"obs alignment error")

            total_eps+=1
            total_steps+=T
            lengths.append(T)
            last.extend(np.unique(g["actions"][:,-1]).tolist())

            success_rewards += int(g["rewards"][-1] == 1)
            success_dones += int(g["dones"][-1] == 1)

req(total_eps==500,"episode count mismatch")
req(total_steps==62250,"timestep count mismatch")
req(min(lengths)==75 and max(lengths)==197,"length range mismatch")
req(sorted(set(float(x) for x in last))==[-1.0,1.0],
    "unexpected final action values")
req(success_rewards==500,"terminal reward mismatch")
req(success_dones==500,"terminal done mismatch")

req(ep["summary"]["total_episode_count"]==500,"prior episode audit mismatch")
req(ep["summary"]["total_timestep_count"]==62250,"prior step audit mismatch")
req(sem["real_demonstration_episodes_verified"]==500,"semantics audit mismatch")
req(sem["total_timesteps_verified"]==62250,"semantics audit mismatch")
req(sem["real_reasoning_annotations_accepted"]==0,"fake labels")
req(sem["real_episode_safe_splits_verified"] is False,"fake split")

print("PASS: 10/10 HDF5 files match pinned remote sizes")
print("PASS: 500/500 real demonstration groups")
print("PASS: 62,250/62,250 aligned timesteps")
print("PASS: all 500 terminal rewards equal 1")
print("PASS: all 500 terminal dones equal 1")
print("PASS: action shape is consistently 7-D")
print("PASS: final control dimension is binary {-1,+1}")
print("PASS: OSC_POSE metadata verified")
print("PASS: gripper sign convention remains unassigned")
print("PASS: zero real reasoning annotations")
print("PASS: no real train/validation/test split claimed")

report=f"""# Day 18 Block 2 — Real LIBERO-Spatial Demonstration Inventory

**Scheduled research date:** October 3, 2026.

**Catch-up execution:** October 7, 2026.

**Starting checkpoint:** `4589164`.

## Acquisition provenance

Source repository:
`yifengzhu-hf/LIBERO-datasets`

Pinned revision:
`f13aa24a3da8c43c7225569f28c562979fa0e35a`

Downloaded suite:
`libero_spatial`

Files: **10 HDF5 files**

Total bytes: **6,237,050,764**

## Verified real data

Demonstration groups: **500**

Total aligned timesteps: **62,250**

Episodes per task file: **50**

Episode-length range: **75–197 timesteps**

Terminal `reward=1`: **500/500**

Terminal `done=1`: **500/500**

Dataset tag: `libero-v1`

Robot: Panda

Controller metadata: `OSC_POSE`

## Observations

Each audited timestep contains aligned:

- `agentview_rgb`
- `eye_in_hand_rgb`
- `ee_pos`
- `ee_ori`
- `ee_states`
- `gripper_states`
- `joint_states`

Actions are consistently shape `[T, 7]`.

The final action component has exactly two observed values:
`-1.0` and `+1.0`.

LIBERO's local action-reduction code preserves the first
three action components and the final action component when
reducing a longer action to four dimensions. Together with
the OSC pose configuration, this supports interpreting the
final component as the gripper/control channel.

The exact sign convention (`-1` versus `+1` as open/close)
has not yet been independently established and is therefore
left unresolved.

## Scientific status

Real LIBERO demonstration episodes are now locally available
and structurally verified.

This does **not** establish five-field reasoning labels.

Accepted real `(q,e,rho,u,g)` annotations: **0**.

No real leakage-safe train/validation/test partition has
yet been created.

No model inference, adapter training, or simulator rollout
was performed during the structural audit.

G1–G7 remain unverified.
"""

Path(REPORT).parent.mkdir(parents=True,exist_ok=True)
Path(REPORT).write_text(report)

note="""# Day 18 Block 2 — Real Demonstration Interpretation

Block 2 materially changes the available evidence.

Ten pinned LIBERO-Spatial HDF5 files were downloaded and
structurally inspected.

The dataset contains 500 demonstration episodes and 62,250
aligned timesteps across ten spatial tasks.

All 500 recorded episodes terminate with reward=1 and done=1.

Actions are seven-dimensional. The first six dimensions are
associated with the OSC_POSE arm-control representation and
the final binary dimension is the preserved non-pose control
channel consistent with gripper control.

The sign convention of that final channel is not yet formally
assigned.

No reasoning annotation has yet been accepted, so G2 remains
unverified.

No leakage-safe real split has been created, so G3 remains
unverified.

G1 and G4–G7 also remain unverified.

No inference, training or simulator rollout occurred.
"""

Path(NOTE).write_text(note)

daily=Path(DAILY).read_text()

daily=daily.replace(
    "**Block 1 status:** Independently verified; Git checkpoint pending.",
    "**Block 1 status:** Independently verified and committed as `4589164`."
)

old="""## Remaining Day 18 Blocks

Block 2: demonstration acquisition and structural inventory.

Block 3: real episode/action/observation contract.

Block 4: readiness assessment and Day 18 closure.
"""

new="""## Block 2 — Real Demonstration Acquisition and Structural Inventory

Downloaded the pinned `libero_spatial` demonstration suite.

Verified 10 HDF5 task files containing 500 real demonstration
groups and 62,250 aligned timesteps.

Each task file contains 50 demonstrations.

Episode lengths range from 75 to 197 timesteps.

All 500 episodes terminate with `reward=1` and `done=1`.

Verified RGB, end-effector, gripper and joint observations,
together with 7-D actions.

The final action component is binary {-1,+1}. Its position as
the preserved non-pose control channel is consistent with
gripper control, but the sign convention remains unverified.

Accepted real reasoning annotations remain 0.

No real episode-safe data split has yet been produced.

G1–G7 remain unverified.

**Block 2 status:** Independently verified; Git checkpoint pending.

## Remaining Day 18 Blocks

Block 3: real episode/action/observation contract.

Block 4: readiness assessment and Day 18 closure.
"""

req(old in daily,"daily ending changed")
Path(DAILY).write_text(daily.replace(old,new))

ledger=Path(LEDGER).read_text()
heading="## Day 18 Block 2 — Verified Real LIBERO-Spatial Demonstrations"
req(heading not in ledger,"duplicate ledger entry")

entry=f"""{heading}

**Scheduled research date:** October 3, 2026.

**Evidence:** 10 pinned LIBERO-Spatial HDF5 files; 500
demonstration episodes; 62,250 aligned timesteps; 500/500
terminal reward=1 and done=1; consistent 7-D actions.

**Action interpretation:** OSC_POSE metadata is verified.
The final binary action component is the preserved non-pose
control channel consistent with gripper control. Its open/close
sign convention remains unresolved.

**Reasoning labels:** 0 accepted.

**Real episode-safe splits:** not yet verified.

**Readiness:** G1–G7 remain unverified.

**Model activity:** zero inference, training and simulator rollout.
"""

Path(LEDGER).write_text(
    ledger.rstrip()+"\n\n"+entry.strip()+"\n"
)

print("PASS: Block 2 report created")
print("PASS: Day 18 daily record updated")
print("PASS: Paper 1 ledger updated")
print("PASS: G1-G7 remain unverified")
print("DAY 18 BLOCK 2 CLOSURE: PASS")
