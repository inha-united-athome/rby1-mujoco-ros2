import mujoco
import mujoco.viewer
import numpy as np
import hydra
import cv2

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
from cv_bridge import CvBridge
from geometry_msgs.msg import TransformStamped
from tf2_ros import TransformBroadcaster
from sensor_msgs.msg import LaserScan


class MujocoRosNode(Node):
    def __init__(self, model, data):
        super().__init__("mujoco_ros_node")
        
        self.model = model
        self.data = data

        # Wheel parameters
        self.wheel_radius = 0.1      # wheel radius (m)
        self.wheel_base   = 0.531    # distance between wheels (m)

        # Wheel Actuator IDs
        self.left_wheel_id  = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "left_wheel_act")
        self.right_wheel_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "right_wheel_act")

        self.cmd_sub = self.create_subscription(Twist, "/cmd_vel", self.drive_callback, 10)
        self.pub_odom = self.create_publisher(Odometry, "/odom", 10)

        self.bridge = CvBridge()
        self.pub_img_head  = self.create_publisher(Image, "/head_cam/image", 10)
        self.pub_img_right = self.create_publisher(Image, "/right_hand_cam/image", 10)
        self.pub_img_left  = self.create_publisher(Image, "/left_hand_cam/image", 10)

        self.tf_br = TransformBroadcaster(self)

        self.base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
        self.cam_head_id  = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "head_cam")
        self.cam_right_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "right_hand_cam")
        self.cam_left_id  = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "left_hand_cam")

        self.num_beams = 360
        self.min_angle = 0.0
        self.max_angle = 2 * np.pi
        self.inc_angle = (self.max_angle - self.min_angle) / self.num_beams
        self.lidar_min_range = 0.05
        self.lidar_max_range = 10.0

        self.lidar0_origin = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "lidar0_origin")
        self.lidar1_origin = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "lidar1_origin")

        self.pub_lidar0 = self.create_publisher(LaserScan, "/lidar0/scan", 10)
        self.pub_lidar1 = self.create_publisher(LaserScan, "/lidar1/scan", 10)

        self.lidar0_sites = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"lidar0_beam")
                             for i in range(360)]
        self.lidar1_sites = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"lidar1_beam")
                             for i in range(360)]

        self.lidar0_frame = "lidar0"
        self.lidar1_frame = "lidar1"

        self.pub_merged = self.create_publisher(LaserScan, "/scan", 10)

    def compute_lidar_scan(self, site_id, num_beams=360, max_range=10.0):
        if num_beams is None:
            num_beams = self.num_beams
        if max_range is None:
            max_range = self.lidar_max_range

        ranges = []

        origin = self.data.site_xpos[site_id]  # (3,)
        R = self.data.site_xmat[site_id].reshape(3,3)

        geomgroup = np.ones(6, dtype=np.uint8)
        geomid = np.zeros(1, dtype=np.int32)

        RANGE_CUTOFF = 0.4

        for i in range(num_beams):
            angle = self.min_angle + i * self.inc_angle

            local_dir = np.array([np.cos(angle), np.sin(angle), 0.0])
            direction = R @ local_dir
            direction /= np.linalg.norm(direction)
    
            # cast ray
            dist = mujoco.mj_ray(
                self.model, self.data,
                origin, direction,
                geomgroup,
                1,
                -1,
                geomid
            )

            if dist > 0.0 and dist < RANGE_CUTOFF:
                ranges.append(max_range)
                continue

            if dist <= 0 or dist >= 1e6:
                ranges.append(max_range)
            else:
                ranges.append(min(dist, max_range))

        return ranges

    def publish_lidar_scan(self, ranges, stamp, lidar, frame_id):
        msg = LaserScan()
        msg.header.stamp = stamp
        msg.header.frame_id = frame_id

        msg.angle_min = self.min_angle
        msg.angle_max = self.max_angle
        msg.angle_increment = self.inc_angle

        msg.range_min = self.lidar_min_range
        msg.range_max = self.lidar_max_range
        msg.ranges = ranges

        lidar.publish(msg)

    def publish_merged_scan(self, r0, r1, stamp):
        N = self.num_beams
        angle_min = self.min_angle
        angle_inc = self.inc_angle
        max_range = self.lidar_max_range

        base_pos = self.data.xpos[self.base_id].copy()  # (3,)
        base_rot = self.data.xmat[self.base_id].reshape(3, 3)
        R_base_world = base_rot.T    

        merged_ranges = [max_range] * N

        def accumulate_from_lidar(site_id, ranges):
            origin = self.data.site_xpos[site_id].copy()
            R = self.data.site_xmat[site_id].reshape(3, 3)

            for i in range(N):
                r = ranges[i]
                if r <= 0.0 or r >= max_range:
                    continue

                angle_local = angle_min + i * angle_inc
                local_dir = np.array([np.cos(angle_local), np.sin(angle_local), 0.0])

                dir_world = R @ local_dir
                dir_world /= np.linalg.norm(dir_world)

                hit_world = origin + r * dir_world

                v_world = hit_world - base_pos
                v_base  = R_base_world @ v_world

                dist_base = np.linalg.norm(v_base[:2])
                if dist_base <= 0.0:
                    continue

                theta = np.arctan2(v_base[1], v_base[0])
                if theta < 0:
                    theta += 2 * np.pi

                j = int((theta - angle_min) / angle_inc)
                if j < 0 or j >= N:
                    continue

                if dist_base < merged_ranges[j]:
                    merged_ranges[j] = dist_base

        accumulate_from_lidar(self.lidar0_origin, r0)
        accumulate_from_lidar(self.lidar1_origin, r1)

        merged = LaserScan()
        merged.header.stamp = stamp
        merged.header.frame_id = "base_link"

        merged.angle_min = self.min_angle
        merged.angle_max = self.max_angle
        merged.angle_increment = self.inc_angle

        merged.range_min = 0.05
        merged.range_max = self.lidar_max_range
        merged.ranges = merged_ranges

        self.pub_merged.publish(merged)

    def publish_tf(self, stamp, parent, child, pos, quat):
        tf_msg = TransformStamped()

        tf_msg.header.stamp = stamp
        tf_msg.header.frame_id = parent
        tf_msg.child_frame_id = child

        tf_msg.transform.translation.x = float(pos[0])
        tf_msg.transform.translation.y = float(pos[1])
        tf_msg.transform.translation.z = float(pos[2])

        tf_msg.transform.rotation.w = float(quat[0])
        tf_msg.transform.rotation.x = float(quat[1])
        tf_msg.transform.rotation.y = float(quat[2])
        tf_msg.transform.rotation.z = float(quat[3])

        self.tf_br.sendTransform(tf_msg)

    def pub_odometry(self, stamp):
        msg = Odometry()
        msg.header.stamp = stamp
        msg.header.frame_id = "odom"
        msg.child_frame_id = "base_link"

        world_pos = self.data.xpos[self.base_id]
        world_quat = self.data.xquat[self.base_id]

        msg.pose.pose.position.x = world_pos[0]
        msg.pose.pose.position.y = world_pos[1]
        msg.pose.pose.position.z = world_pos[2]

        msg.pose.pose.orientation.w = world_quat[0]
        msg.pose.pose.orientation.x = world_quat[1]
        msg.pose.pose.orientation.y = world_quat[2]
        msg.pose.pose.orientation.z = world_quat[3]

        msg.twist.twist.linear.x = self.data.cvel[self.base_id][0]
        msg.twist.twist.linear.y = self.data.cvel[self.base_id][1]
        msg.twist.twist.linear.z = self.data.cvel[self.base_id][2]

        msg.twist.twist.angular.x = self.data.cvel[self.base_id][3]
        msg.twist.twist.angular.y = self.data.cvel[self.base_id][4]
        msg.twist.twist.angular.z = self.data.cvel[self.base_id][5]

        self.pub_odom.publish(msg)

    def pub_image(self, img, stamp, frame_id, pub):
        msg = self.bridge.cv2_to_imgmsg(img, encoding="bgr8")
        msg.header.stamp = stamp
        msg.header.frame_id = frame_id
        pub.publish(msg)

    def drive_callback(self, msg):
        v = msg.linear.x * 10
        w = msg.angular.z * 7.5

        wl = (v - w * self.wheel_base / 2.0) / self.wheel_radius
        wr = (v + w * self.wheel_base / 2.0) / self.wheel_radius

        self.data.ctrl[self.left_wheel_id]  = wl
        self.data.ctrl[self.right_wheel_id] = wr

    def mat2quat(self, mat):
        m = mat.reshape(3,3)
        qw = np.sqrt(1 + m[0,0] + m[1,1] + m[2,2]) / 2
        qx = (m[2,1] - m[1,2]) / (4*qw)
        qy = (m[0,2] - m[2,0]) / (4*qw)
        qz = (m[1,0] - m[0,1]) / (4*qw)
        return np.array([qw, qx, qy, qz])

@hydra.main(config_path="../config", config_name="cfg_rby1_base", version_base=None)
def main(cfg):
    rclpy.init()

    model = mujoco.MjModel.from_xml_path(cfg.scene_path)
    data = mujoco.MjData(model)

    ros_node = MujocoRosNode(model, data)

    # Spawn the robot
    data.qpos[:3] = cfg.robot.spawn.xyz
    data.qpos[3:7] = cfg.robot.spawn.quat
    mujoco.mj_forward(model, data)

    renderer_head  = mujoco.Renderer(model, cfg.camera.head.height, cfg.camera.head.width)
    renderer_right = mujoco.Renderer(model, cfg.camera.right_hand.height, cfg.camera.right_hand.width)
    renderer_left  = mujoco.Renderer(model, cfg.camera.left_hand.height, cfg.camera.left_hand.width)

    # Simulation Viewer
    with mujoco.viewer.launch_passive(model, data) as viewer:
        scan_time = 0.0
        scan_interval = 0.05 # 20Hz

        ee_r_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "EE_BODY_R")
        ee_l_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "EE_BODY_L")

        traj_r = []
        traj_l = []

        step_counter = 0
        SAMPLE_RATE = 7
        MAX_POINTS  = 500

        while viewer.is_running():
            mujoco.mj_step(model, data)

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

            viewer.sync()
            stamp = ros_node.get_clock().now().to_msg()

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

    ros_node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()