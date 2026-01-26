import mujoco
import mujoco.viewer
import cv2
import rclpy
import numpy as np
from omegaconf import OmegaConf
import click

from sim_launch import MujocoRosNode
from keyboard_teleop import KeyboardTeleop

def run_sim(cfg):
    rclpy.init()

    model = mujoco.MjModel.from_xml_path(cfg.scene_path)
    data = mujoco.MjData(model)

    teleop = KeyboardTeleop(model, data)
    listener = teleop.start()

    ros_node = MujocoRosNode(model, data)

    data.qpos[:3] = cfg.robot.spawn.xyz
    data.qpos[3:7] = cfg.robot.spawn.quat
    mujoco.mj_forward(model, data)

    renderer_head  = mujoco.Renderer(model, cfg.camera.head.height, cfg.camera.head.width)
    renderer_right = mujoco.Renderer(model, cfg.camera.right_hand.height, cfg.camera.right_hand.width)
    renderer_left  = mujoco.Renderer(model, cfg.camera.left_hand.height, cfg.camera.left_hand.width)

    click.secho("\n=====================================", fg="yellow")
    click.secho("           Keyboard Teleop          ", fg="yellow", bold=True)
    click.secho("=====================================", fg="yellow")
    click.secho("      [R] Set Ready Pose", fg="cyan")
    click.secho("      [T] Set Zero Pose", fg="cyan")
    click.secho("", fg="cyan")
    click.secho("      [W] Move Forward", fg="green")
    click.secho("      [X] Move Backward", fg="green")
    click.secho("      [A] Turn Left", fg="green")
    click.secho("      [D] Turn Right", fg="green")
    click.secho("      [S] Stop", fg="green")
    click.secho("", fg="cyan")
    click.secho("      [Q] Quit Simulation", fg="red")
    click.secho("=====================================\n", fg="yellow")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        scan_time = 0.0
        scan_interval = 0.05 # 20Hz

        # ------------ Visualize ------------
        ee_r_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "EE_BODY_R")
        ee_l_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "EE_BODY_L")

        traj_r = []
        traj_l = []

        step_counter = 0
        SAMPLE_RATE = 7
        MAX_POINTS  = 1500
        # -----------------------------------

        while viewer.is_running() and not teleop.stop_flag:
            teleop.update()
            mujoco.mj_step(model, data)

            # -----------------------------------
            with viewer.lock():
                p_r = data.xpos[ee_r_id].copy()
                p_l = data.xpos[ee_l_id].copy()

                step_counter += 1
                if step_counter % SAMPLE_RATE == 0:
                    traj_r.append(p_r)
                    traj_l.append(p_l)
                    traj_r = traj_r[-MAX_POINTS:]
                    traj_l = traj_l[-MAX_POINTS:]

                scn = viewer.user_scn
                i = 0 

                for p in traj_r:
                    mujoco.mjv_initGeom(
                        scn.geoms[i],
                        type=mujoco.mjtGeom.mjGEOM_SPHERE,
                        size=[0.01, 0.01, 0.01],
                        pos=p,
                        mat=np.eye(3).flatten(),
                        rgba=[0.0, 1.0, 1.0, 1.0],
                    )
                    i += 1

                for p in traj_l:
                    mujoco.mjv_initGeom(
                        scn.geoms[i],
                        type=mujoco.mjtGeom.mjGEOM_SPHERE,
                        size=[0.01, 0.01, 0.01],
                        pos=p,
                        mat=np.eye(3).flatten(),
                        rgba=[1.0, 0.0, 1.0, 1.0],
                    )
                    i += 1

                scn.ngeom = i
            # -----------------------------------

            viewer.sync()

            stamp = ros_node.get_clock().now().to_msg()
            rclpy.spin_once(ros_node, timeout_sec=0)

            ros_node.publish_tf(stamp, "odom", "base_link",
                                ros_node.data.xpos[ros_node.base_id],
                                ros_node.data.xquat[ros_node.base_id])
            for child, cid in [
                ("head_cam", ros_node.cam_head_id),
                ("right_hand_cam", ros_node.cam_right_id),
                ("left_hand_cam", ros_node.cam_left_id)
            ]:
                world_cam_pos = ros_node.data.cam_xpos[cid]
                world_cam_rot = ros_node.data.cam_xmat[cid].reshape(3,3)

                world_base_pos = ros_node.data.xpos[ros_node.base_id]
                world_base_rot = ros_node.data.xmat[ros_node.base_id].reshape(3,3)

                R_base_world = world_base_rot.T

                pos_local = R_base_world @ (world_cam_pos - world_base_pos)
                R_base_cam = R_base_world @ world_cam_rot

                quat_local = ros_node.mat2quat(R_base_cam)

                ros_node.publish_tf(stamp, "base_link", child, pos_local, quat_local)
            for child, sid in [
                (ros_node.lidar0_frame, ros_node.lidar0_origin),
                (ros_node.lidar1_frame, ros_node.lidar1_origin)
            ]:
                world_lidar_pos = ros_node.data.site_xpos[sid]
                world_lidar_rot = ros_node.data.site_xmat[sid].reshape(3,3)

                world_base_pos = ros_node.data.xpos[ros_node.base_id]
                world_base_rot = ros_node.data.xmat[ros_node.base_id].reshape(3,3)

                R_base_world = world_base_rot.T

                pos_local = R_base_world @ (world_lidar_pos - world_base_pos)
                R_base_lidar = world_lidar_rot @ R_base_world
                quat_local = ros_node.mat2quat(R_base_lidar)

                ros_node.publish_tf(stamp, "base_link", child, pos_local, quat_local)

            ros_node.pub_odometry(stamp)

            renderer_head.update_scene(data, camera=cfg.camera.head.name)
            img_head = renderer_head.render()
            img_head = cv2.cvtColor(cv2.flip(img_head, -1), cv2.COLOR_RGB2BGR)
            ros_node.pub_image(img_head, stamp, "head_cam", ros_node.pub_img_head)

            renderer_right.update_scene(data, camera=cfg.camera.right_hand.name)
            img_right = renderer_right.render()
            img_right = cv2.cvtColor(img_right, cv2.COLOR_RGB2BGR)
            ros_node.pub_image(img_right, stamp, "right_hand_cam", ros_node.pub_img_right)

            renderer_left.update_scene(data, camera=cfg.camera.left_hand.name)
            img_left = renderer_left.render()
            img_left = cv2.cvtColor(img_left, cv2.COLOR_RGB2BGR)
            ros_node.pub_image(img_left, stamp, "left_hand_cam", ros_node.pub_img_left)

            now = ros_node.get_clock().now().nanoseconds * 1e-9
            if now - scan_time >= scan_interval:
                scan_time = now

                ranges0 = ros_node.compute_lidar_scan(ros_node.lidar0_origin)
                ranges1 = ros_node.compute_lidar_scan(ros_node.lidar1_origin)

                ros_node.publish_lidar_scan(ranges0, stamp, ros_node.pub_lidar0, ros_node.lidar0_frame)
                ros_node.publish_lidar_scan(ranges1, stamp, ros_node.pub_lidar1, ros_node.lidar1_frame)

                ros_node.publish_merged_scan(ranges0, ranges1, stamp)

    listener.stop()
    ros_node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    cfg = OmegaConf.load("../config/cfg_rby1_base.yaml")
    run_sim(cfg)