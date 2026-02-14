import trimesh
import numpy as np

from grasp import compute_antipodal_pairs, generate_gripper_states, Grasp
from planning.robot.geometry import get_gripper_open_ratio

# TODO: Fill in your mesh path
mesh = trimesh.load_mesh("your_mesh.obj")

# === 1) Generate antipodal point pairs (raw candidates) ===
pairs = compute_antipodal_pairs(
    mesh,
    sample_budget=200,
    antipodal_thres=0.95,
    clearance=1.0,
    sparsity=0.05,
    collision_meshes=[],
    ground_z=0.0,
    visualize=False,
    verbose=True,
)

# === 2) Generate gripper pose candidates from each pair ===
# TODO: Fill in your gripper type and open ratio policy
gripper_type = "robotiq_85"

grasp_candidates = []
grasp_id = 0
for pair in pairs:
    open_ratio = get_gripper_open_ratio(gripper_type, pair)
    if open_ratio is None or open_ratio > 0.95:
        continue

    pos_list, quat_list = generate_gripper_states(
        gripper_type,
        pair,
        open_ratio,
        sample_budget=10,
    )
    for pos, quat in zip(pos_list, quat_list):
        grasp_candidates.append(Grasp(part_id=0, grasp_id=grasp_id, pos=pos, quat=quat, open_ratio=open_ratio))
        grasp_id += 1

# === 3) Feasibility filtering (collision + IK + path) ===
# IMPORTANT: Fill in everything below. This block mirrors the pipeline in run_grasp_arm_gen.py.

# --- Placeholders you must fill ---
# TODO: Gripper/arm types and sensors
arm_type = "ur5e"
has_ft_sensor = {"move": False, "hold": False}

# TODO: Assembly/part setup
asset_folder = "PATH/TO/ASSETS"
assembly_dir = "PATH/TO/ASSEMBLY"
preced_graph = None  # Your precedence graph object
part_id = 0

# TODO: Create a GraspArmGenerator (see run_grasp_arm_gen.py for full init)
from run_grasp_arm_gen import GraspArmGenerator

generator = GraspArmGenerator(
    asset_folder=asset_folder,
    assembly_dir=assembly_dir,
    preced_graph=preced_graph,
    gripper_type=gripper_type,
    arm_type=arm_type,
    has_ft_sensor=has_ft_sensor,
    seed=0,
    n_surface_pt=200,
    n_angle=10,
    antipodal_thres=0.95,
)

# --- Perform the three checks ---
feasible_grasps = []
for grasp in grasp_candidates:
    # 1) Gripper collision filtering
    # 2) IK reachability
    # 3) Simple path collision checking
    # These are all performed inside check_grasp_feasible()
    result = generator.check_grasp_feasible(grasp, part_id=part_id, verbose=False)
    if result is not None:
        feasible_grasps.append(result)

print(f"Feasible grasps: {len(feasible_grasps)}")