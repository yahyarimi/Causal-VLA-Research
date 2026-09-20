"""
Canonical trial representation for causal VLA experiments.

Each TrialRecord stores one experimental condition for one
LIBERO task and benchmark initial state.

The schema is intentionally model-independent so the same
evaluation infrastructure can later store results from:

- diagnostic controllers
- OpenVLA
- reasoning-conditioned VLA models
- proposed causal-faithfulness models
"""

from dataclasses import asdict, dataclass
from typing import Any, Dict


@dataclass
class TrialRecord:
    # ----------------------------------------------------------
    # Experiment identity
    # ----------------------------------------------------------

    trial_id: str

    task_suite: str

    task_id: int

    init_state_id: int

    condition: str

    intervention_type: str

    policy_name: str


    # ----------------------------------------------------------
    # Task / reasoning information
    # ----------------------------------------------------------

    instruction: str

    reasoning_text: str

    target_entity: str


    # ----------------------------------------------------------
    # Experimental-control information
    # ----------------------------------------------------------

    image_hash: str

    initial_eef_x: float

    initial_eef_y: float

    initial_eef_z: float


    # ----------------------------------------------------------
    # Robot action
    # ----------------------------------------------------------

    action_x: float

    action_y: float

    action_z: float

    action_rx: float

    action_ry: float

    action_rz: float

    action_gripper: float


    # ----------------------------------------------------------
    # Physical response
    # ----------------------------------------------------------

    eef_delta_x: float

    eef_delta_y: float

    eef_delta_z: float


    # ----------------------------------------------------------
    # Target-distance measurements
    # ----------------------------------------------------------

    distance_before: float

    distance_after: float

    distance_reduction: float


    # ----------------------------------------------------------
    # Faithfulness / behavior measurements
    # ----------------------------------------------------------

    action_target_alignment: float

    physical_target_alignment: float

    target_control_margin: float


    # ----------------------------------------------------------
    # Environment result
    # ----------------------------------------------------------

    task_success: bool


    def to_dict(self) -> Dict[str, Any]:
        """
        Convert trial into a serializable dictionary.
        """

        return asdict(self)
