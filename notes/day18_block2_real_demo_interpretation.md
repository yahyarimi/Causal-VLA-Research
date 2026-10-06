# Day 18 Block 2 — Real Demonstration Interpretation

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
