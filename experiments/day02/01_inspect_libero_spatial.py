from pathlib import Path

from libero.libero import benchmark, get_libero_path


SUITE_NAME = "libero_spatial"


print("=" * 80)
print("DAY 2 - LIBERO-SPATIAL BENCHMARK INSPECTION")
print("=" * 80)


# ==============================================================
# 1. Discover all benchmark suites
# ==============================================================

benchmark_dict = benchmark.get_benchmark_dict()

print("\nAvailable benchmark suites:\n")

for name in benchmark_dict:
    print(f"  - {name}")


# ==============================================================
# 2. Load LIBERO-Spatial
# ==============================================================

if SUITE_NAME not in benchmark_dict:
    raise RuntimeError(f"{SUITE_NAME} was not found.")


task_suite = benchmark_dict[SUITE_NAME]()

print("\n" + "=" * 80)
print("SELECTED BENCHMARK")
print("=" * 80)

print("Suite name      :", SUITE_NAME)
print("Number of tasks :", task_suite.n_tasks)


# ==============================================================
# 3. Inspect all tasks
# ==============================================================

print("\n" + "=" * 80)
print("LIBERO-SPATIAL TASK INVENTORY")
print("=" * 80)


for task_id in range(task_suite.n_tasks):

    task = task_suite.get_task(task_id)

    print(f"\n--- Task {task_id} ---")

    print("Name        :", task.name)
    print("Instruction :", task.language)

    print("Problem dir :", task.problem_folder)
    print("BDDL file   :", task.bddl_file)

    if hasattr(task, "init_states_file"):
        print("Init file   :", task.init_states_file)


# ==============================================================
# 4. Inspect Task 0 carefully
# ==============================================================

task_id = 0
task = task_suite.get_task(task_id)

print("\n" + "=" * 80)
print("DETAILED INSPECTION OF TASK 0")
print("=" * 80)

print("\nTask name:")
print(task.name)

print("\nLanguage instruction:")
print(task.language)


# --------------------------------------------------------------
# Find BDDL file
# --------------------------------------------------------------

bddl_root = Path(get_libero_path("bddl_files"))

bddl_path = (
    bddl_root
    / task.problem_folder
    / task.bddl_file
)

print("\nBDDL path:")
print(bddl_path)

print("\nBDDL exists:")
print(bddl_path.exists())


# --------------------------------------------------------------
# Load benchmark initialization states
# --------------------------------------------------------------

init_states = task_suite.get_task_init_states(task_id)

print("\nInitial states:")
print("Type             :", type(init_states))
print("Number of states :", len(init_states))

if hasattr(init_states, "shape"):
    print("Tensor shape     :", init_states.shape)

if hasattr(init_states, "dtype"):
    print("Data type        :", init_states.dtype)

if len(init_states) > 0:
    print("First state shape:", getattr(init_states[0], "shape", "N/A"))


print("\n" + "=" * 80)
print("STAGE 1 BENCHMARK INSPECTION PASSED")
print("=" * 80)