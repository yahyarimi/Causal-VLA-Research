import os
import numpy as np

# Use EGL for headless MuJoCo rendering on the NVIDIA GPU.
os.environ.setdefault("MUJOCO_GL", "egl")

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv


SUITE_NAME = "libero_spatial"
TASK_ID = 0
INIT_STATE_ID = 0
IMAGE_SIZE = 128


def describe_value(name, value):
    """Print useful information about one observation entry."""
    print(f"\n{name}")

    if isinstance(value, np.ndarray):
        print("  type   :", type(value))
        print("  shape  :", value.shape)
        print("  dtype  :", value.dtype)

        if value.size > 0 and np.issubdtype(value.dtype, np.number):
            print("  min    :", np.min(value))
            print("  max    :", np.max(value))
            print("  mean   :", np.mean(value))

        if value.ndim == 1 and value.size <= 20:
            print("  values :", value)
    else:
        print("  type   :", type(value))
        print("  value  :", value)


print("=" * 80)
print("DAY 2 - STAGE 3: LIBERO ENVIRONMENT INSPECTION")
print("=" * 80)

# ------------------------------------------------------------------
# 1. Load task
# ------------------------------------------------------------------

benchmark_dict = benchmark.get_benchmark_dict()
task_suite = benchmark_dict[SUITE_NAME]()
task = task_suite.get_task(TASK_ID)

bddl_file = os.path.join(
    get_libero_path("bddl_files"),
    task.problem_folder,
    task.bddl_file,
)

print("\nTask")
print("----")
print("Suite       :", SUITE_NAME)
print("Task ID     :", TASK_ID)
print("Instruction :", task.language)
print("BDDL file   :", bddl_file)

# ------------------------------------------------------------------
# 2. Construct simulator
# ------------------------------------------------------------------

env_args = {
    "bddl_file_name": bddl_file,
    "camera_heights": IMAGE_SIZE,
    "camera_widths": IMAGE_SIZE,
}

print("\nCreating OffScreenRenderEnv...")

env = OffScreenRenderEnv(**env_args)
env.seed(0)

print("Environment created successfully.")

# ------------------------------------------------------------------
# 3. Reset and load benchmark initial state
# ------------------------------------------------------------------

print("\nResetting environment...")

obs_reset = env.reset()

print("Initial random reset complete.")

init_states = task_suite.get_task_init_states(TASK_ID)

print("Available benchmark states :", len(init_states))
print("Selected state             :", INIT_STATE_ID)
print("State vector shape         :", init_states[INIT_STATE_ID].shape)

obs = env.set_init_state(init_states[INIT_STATE_ID])

print("Benchmark initial state loaded successfully.")

# ------------------------------------------------------------------
# 4. Inspect observation dictionary
# ------------------------------------------------------------------

print("\n" + "=" * 80)
print("OBSERVATION DICTIONARY")
print("=" * 80)

print("\nObservation container type:", type(obs))
print("Number of observation keys:", len(obs))

print("\nKeys:")
for key in obs.keys():
    print("  -", key)

print("\n" + "=" * 80)
print("OBSERVATION DETAILS")
print("=" * 80)

for key, value in obs.items():
    describe_value(key, value)

# ------------------------------------------------------------------
# 5. Inspect action space
# ------------------------------------------------------------------

print("\n" + "=" * 80)
print("ACTION INTERFACE")
print("=" * 80)

try:
    action_low, action_high = env.env.action_spec

    print("\nAction dimension :", len(action_low))
    print("Lower bounds     :", action_low)
    print("Upper bounds     :", action_high)

except Exception as exc:
    print("\nCould not access env.env.action_spec:")
    print(type(exc).__name__, exc)

# ------------------------------------------------------------------
# 6. Check success at initial state
# ------------------------------------------------------------------

try:
    success = env.check_success()
    print("\nInitial task success:", success)
except Exception as exc:
    print("\nCould not query success:")
    print(type(exc).__name__, exc)

# ------------------------------------------------------------------
# 7. One no-op step
# ------------------------------------------------------------------

dummy_action = np.zeros(7, dtype=np.float32)

print("\nTaking one zero-action step:")
print(dummy_action)

obs_next, reward, done, info = env.step(dummy_action)

print("\nStep result")
print("-----------")
print("Reward :", reward)
print("Done   :", done)
print("Info   :", info)

# Compare selected robot observations if present
print("\nSelected state changes after one zero-action step:")

interesting_keys = [
    "robot0_eef_pos",
    "robot0_eef_quat",
    "robot0_gripper_qpos",
    "robot0_joint_pos",
]

for key in interesting_keys:
    if key in obs and key in obs_next:
        delta = np.asarray(obs_next[key]) - np.asarray(obs[key])

        print(f"\n{key}")
        print("  before:", obs[key])
        print("  after :", obs_next[key])
        print("  delta :", delta)

# ------------------------------------------------------------------
# 8. Close simulator
# ------------------------------------------------------------------

env.close()

print("\n" + "=" * 80)
print("STAGE 3 ENVIRONMENT INSPECTION PASSED")
print("=" * 80)