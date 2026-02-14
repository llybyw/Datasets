import os
import sys

project_base_dir = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.append(project_base_dir)

import numpy as np
import trimesh

from assets.transform import get_transform_from_path
from planning.robot.util_grasp import compute_antipodal_pairs, generate_gripper_states
from planning.robot.util_arm import (
    get_arm_chain,
    get_ik_target_orientation,
    get_gripper_pos_quat_from_arm_q,
    get_ft_pos_from_gripper_pos_quat,
)
from planning.robot.workcell import get_dual_arm_box
from planning.robot.geometry import (
    load_arm_meshes,
    get_arm_meshes_transforms,
    get_gripper_meshes_transforms,
    get_buffered_arm_meshes,
    get_gripper_open_ratio,
)
from run_grasp_gen import GraspGenerator, Grasp
from utils.parallel import parallel_execute


class GraspArmGenerator(GraspGenerator):
    """
    Simplified generator that only performs three checks on grasp candidates:
    1) Gripper collision filtering (gripper vs parts/ground).
    2) IK reachability.
    3) Simple path collision checking along the part path.
    """

    def __init__(
        self,
        asset_folder,
        assembly_dir,
        preced_graph,
        gripper_type=None,
        arm_type=None,
        has_ft_sensor=None,
        seed=0,
        n_surface_pt=100,
        n_angle=10,
        antipodal_thres=0.95,
        ik_optimizer=None,
        ik_regularization=None,
        offset_delta=0.0,
        reduced_limit=0.0,
    ):
        super().__init__(
            asset_folder,
            assembly_dir,
            preced_graph,
            gripper_type=gripper_type,
            arm_type=arm_type,
            has_ft_sensor=has_ft_sensor["move"] or has_ft_sensor["hold"],
            seed=seed,
            n_surface_pt=n_surface_pt,
            n_angle=n_angle,
            antipodal_thres=antipodal_thres,
            offset_delta=offset_delta,
        )

        self.arm_type = arm_type
        self.arm_meshes = load_arm_meshes(arm_type, asset_folder)
        self.arm_meshes_buffered = get_buffered_arm_meshes(self.arm_meshes)
        self.arm_col_manager_buffered = trimesh.collision.CollisionManager()
        for name, mesh in self.arm_meshes_buffered.items():
            self.arm_col_manager_buffered.add_object(name, mesh)

        self.ik_optimizer = ik_optimizer
        self.ik_regularization = ik_regularization
        self.has_ft_sensor = has_ft_sensor

        self.arm_chains = {
            "move": get_arm_chain(arm_type, "move", reduced_limit=reduced_limit),
            "hold": get_arm_chain(arm_type, "hold", reduced_limit=reduced_limit),
        }

        self.box_col_manager = {}
        for motion_type, (box_lower, box_upper) in zip(["move", "hold"], get_dual_arm_box(arm_type)):
            self.box_col_manager[motion_type] = trimesh.collision.CollisionManager()
            box_inner_mesh = trimesh.creation.box(bounds=np.vstack([box_lower - 0.1, box_upper]))
            box_outer_mesh = trimesh.creation.box(bounds=np.vstack([box_lower - 1.0, box_upper + 1.0]))
            box_mesh = box_outer_mesh.difference(box_inner_mesh)
            self.box_col_manager[motion_type].add_object("box", box_mesh)

    def _check_gripper_collisions(self, gripper_transforms, part_id):
        self.apply_transforms_to_col_manager(self.gripper_col_manager, gripper_transforms)
        self.apply_transforms_to_col_manager(self.gripper_col_manager_buffered, gripper_transforms)

        if self.gripper_col_manager_buffered.in_collision_other(self.ground_col_manager):
            return False

        _, contact_data = self.gripper_col_manager_buffered.in_collision_other(self.part_col_manager, return_data=True)
        for cdata in contact_data:
            for part_id_i in self.part_ids:
                if part_id_i == part_id:
                    continue
                if part_id_i in cdata.names:
                    return False

        return True

    def _check_arm_collisions(self, arm_chain, arm_q, part_id, motion_type):
        arm_transforms = get_arm_meshes_transforms(self.arm_meshes_buffered, arm_chain, arm_q)
        self.apply_transforms_to_col_manager(self.arm_col_manager_buffered, arm_transforms)

        if self.arm_col_manager_buffered.in_collision_other(self.ground_col_manager):
            return False
        if self.arm_col_manager_buffered.in_collision_other(self.box_col_manager[motion_type]):
            return False

        _, objs_in_collision = self.arm_col_manager_buffered.in_collision_other(self.part_col_manager, return_names=True)
        for obj_pair in objs_in_collision:
            for part_id_i in self.part_ids:
                if part_id_i == part_id:
                    continue
                if part_id_i in obj_pair:
                    return False

        return True

    def check_grasp_feasible(self, grasp, part_id, verbose=False):
        n_timestep = 3
        path = self.G_preced.nodes[part_id]["path"]
        if path is not None:
            part_transforms = get_transform_from_path(path, n_sample=n_timestep)
        else:
            part_transforms = [np.eye(4)]

        grasps = {
            "move": [grasp.copy() for _ in range(len(part_transforms))],
            "hold": grasp.copy(),
        }

        for timestep, part_transform in enumerate(part_transforms):
            part_rel_transform = part_transform @ np.linalg.inv(part_transforms[0])
            grasp_t = self.transform_grasp(grasp, part_rel_transform)
            grasps["move"][timestep] = grasp_t

            gripper_pos, gripper_quat, open_ratio = grasp_t.pos, grasp_t.quat, grasp_t.open_ratio
            ft_pos = get_ft_pos_from_gripper_pos_quat(self.gripper_type, gripper_pos, gripper_quat)

            part_final_transforms = self.part_final_transforms.copy()
            part_final_transforms[part_id] = part_transform
            self.apply_transforms_to_col_manager(self.part_col_manager, part_final_transforms)

            gripper_transforms = get_gripper_meshes_transforms(
                self.gripper_type,
                self.gripper_meshes,
                gripper_pos,
                gripper_quat,
                np.eye(4),
                min(open_ratio + 0.05, 1.0),
            )
            if not self._check_gripper_collisions(gripper_transforms, part_id):
                if verbose:
                    print("[check_grasp_feasible] gripper collision")
                return None

            for motion_type, arm_chain in self.arm_chains.items():
                if motion_type == "hold" and timestep > 0:
                    continue

                gripper_ori = get_ik_target_orientation(arm_chain, self.gripper_type, gripper_quat)
                arm_q_default = arm_chain.active_to_full(arm_chain.rest_q)
                target_pos = ft_pos if self.has_ft_sensor[motion_type] else gripper_pos

                arm_q, ik_success = arm_chain.inverse_kinematics_above_ground(
                    target_position=target_pos,
                    target_orientation=gripper_ori,
                    orientation_mode="all",
                    initial_position=arm_q_default,
                    optimizer=self.ik_optimizer,
                    regularization_parameter=self.ik_regularization,
                )
                if not ik_success:
                    if verbose:
                        print(f"[check_grasp_feasible] IK failed for {motion_type}")
                    return None

                debug_pos, debug_quat = get_gripper_pos_quat_from_arm_q(
                    arm_chain, arm_q, self.gripper_type, has_ft_sensor=self.has_ft_sensor[motion_type]
                )
                if not (np.allclose(gripper_pos, debug_pos, atol=1e-4) and np.allclose(gripper_quat, debug_quat, atol=1e-4)):
                    if verbose:
                        print(f"[check_grasp_feasible] IK mismatch for {motion_type}")
                    return None

                if not self._check_arm_collisions(arm_chain, arm_q, part_id, motion_type):
                    if verbose:
                        print(f"[check_grasp_feasible] arm collision for {motion_type}")
                    return None

                if motion_type == "move":
                    grasps["move"][timestep].arm_q = arm_q
                else:
                    grasps["hold"].arm_q = arm_q

        return grasps

    def generate_grasps(self, part_id, max_n_grasp=None, n_proc=1, verbose=False):
        grasps_cand = []
        grasp_id = 0

        part_mesh = self.part_meshes[part_id].copy()
        part_mesh.apply_transform(self.part_final_transforms[part_id])

        antipodal_pairs = compute_antipodal_pairs(
            part_mesh,
            sample_budget=self.n_surface_pt,
            antipodal_thres=self.antipodal_thres,
        )
        for antipodal_points in antipodal_pairs:
            open_ratio = get_gripper_open_ratio(self.gripper_type, antipodal_points)
            if open_ratio is None or open_ratio > 0.95:
                continue

            gripper_pos_list, gripper_quat_list = generate_gripper_states(
                self.gripper_type,
                antipodal_points,
                open_ratio,
                self.n_angle,
                offset_delta=self.offset_delta,
            )
            for gripper_pos, gripper_quat in zip(gripper_pos_list, gripper_quat_list):
                grasp = Grasp(part_id, grasp_id, gripper_pos, gripper_quat, open_ratio)
                grasp_id += 1
                grasps_cand.append(grasp)

        grasps = []
        args = [(grasp, part_id, False if n_proc > 1 else verbose) for grasp in grasps_cand]
        for grasp in parallel_execute(self.check_grasp_feasible, args, num_proc=n_proc, show_progress=verbose, desc="grasp generation"):
            if grasp is not None:
                grasps.append(grasp)

        grasps_new = {"move": [], "hold": []}
        for grasp in grasps:
            if grasp["move"] is not None:
                grasps_new["move"].append(grasp["move"])
            if grasp["hold"] is not None:
                grasps_new["hold"].append(grasp["hold"])

        if max_n_grasp is not None and len(grasps_new["move"]) > 0:
            random_move_indices = np.random.choice(
                len(grasps_new["move"]),
                min(max_n_grasp, len(grasps_new["move"])),
                replace=False,
            )
            grasps_new["move"] = [grasps_new["move"][i] for i in random_move_indices]
            grasps_new["hold"] = np.random.choice(
                grasps_new["hold"],
                min(max_n_grasp, len(grasps_new["hold"])),
                replace=False,
            ).tolist()

        if verbose:
            print(
                f"[generate_grasps] {len(grasps_new['move'])} move grasps and {len(grasps_new['hold'])} hold grasps generated for part {part_id}"
            )

        return grasps_new

    def generate_grasps_all(self, max_n_grasp=None, n_proc=1, verbose=False):
        grasps = {part_id: [] for part_id in self.part_ids}
        args = [(part_id, max_n_grasp, max(n_proc // len(self.part_ids), 1), False) for part_id in self.part_ids]
        for grasps_i, ret_arg in parallel_execute(
            self.generate_grasps,
            args,
            num_proc=min(n_proc, len(self.part_ids)),
            return_args=True,
            show_progress=verbose,
            desc="grasp generation",
        ):
            part_id = ret_arg[0]
            grasps[part_id] = grasps_i

        if verbose:
            for part_id, grasps_i in grasps.items():
                print(f"[generate_grasps_all] {len(grasps_i['move'])} move grasps and {len(grasps_i['hold'])} hold grasps generated for part {part_id}")

        return grasps
