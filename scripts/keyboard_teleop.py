import mujoco
from pynput import keyboard
import numpy as np

class KeyboardTeleop:
    def __init__(self, model, data):
        self.model = model
        self.data = data
        self.stop_flag = False

        # ------------------------------------------------
        # Ready pose joint targets
        # ------------------------------------------------
        self.zero_pose = np.zeros_like(self.data.qpos)

        # ------------------------------------------------
        # Ready pose joint targets
        # ------------------------------------------------
        self.ready_torso = np.deg2rad([0.0, 45.0, -90.0, 45.0, 0.0, 0.0])
        self.ready_right = np.deg2rad([0.0, -5.0, 0.0, -120.0, 0.0, 70.0, 0.0])
        self.ready_left  = np.deg2rad([0.0,  5.0, 0.0, -120.0, 0.0, 70.0, 0.0])

        # ------------------------------------------------
        # Joint index lookup
        # ------------------------------------------------
        self.idx_torso = [
            self.model.jnt_qposadr[mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_JOINT, f"torso_{i}"
            )]
            for i in range(6)
        ]
        self.idx_right = [
            self.model.jnt_qposadr[mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_JOINT, f"right_arm_{i}"
            )]
            for i in range(7)
        ]
        self.idx_left = [
            self.model.jnt_qposadr[mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_JOINT, f"left_arm_{i}"
            )]
            for i in range(7)
        ]

        # ------------------------------------------------
        # Actuator index lookup
        # ------------------------------------------------
        self.act_torso = []
        for i in range(6):
            aname = f"link{i+1}_act"
            aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aname)
            self.act_torso.append(aid if aid != -1 else None)

        self.act_right = []
        for i in range(7):
            aname = f"right_arm_{i+1}_act"
            aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aname)
            self.act_right.append(aid if aid != -1 else None)

        self.act_left = []
        for i in range(7):
            aname = f"left_arm_{i+1}_act"
            aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aname)
            self.act_left.append(aid if aid != -1 else None)

        self.left_wheel  = model.actuator("left_wheel_act").id
        self.right_wheel = model.actuator("right_wheel_act").id

        # ------------------------------------------------
        # Interpolation state parameters
        # ------------------------------------------------
        self.ready_active = False
        self.zero_active = False
        self.ready_steps = 300
        self.ready_step_count = 0

        self.ready_qpos = self.data.qpos.copy()
        self.start_qpos = self.data.qpos.copy()

    # ----------------------------------------------------
    # Keyboard listener
    # ----------------------------------------------------
    def start(self):
        listener = keyboard.Listener(
            on_press=self.on_press,
            on_release=self.on_release
        )
        listener.start()
        return listener

    # ----------------------------------------------------
    # Wheel control
    # ----------------------------------------------------
    def set_wheel_speed(self, left, right):
        ctrl = self.data.ctrl.copy()
        ctrl[self.left_wheel]  = left
        ctrl[self.right_wheel] = right
        self.data.ctrl[:] = ctrl

    # ----------------------------------------------------
    # Keyboard press callback
    # ----------------------------------------------------
    def on_press(self, key):
        try:
            k = key.char
        except:
            return

        if k == "r":
            print("[KEY] Set Ready Pose")
            self.start_ready_motion()

        elif k == "t":
            print("[KEY] Set Zero Pose")
            self.start_zero_motion()

        elif k == "q":
            print("[KEY] Quit Simulation")
            self.stop_flag = True

        # Base movement
        elif k == "w": # Forward
            self.set_wheel_speed(60.0, 60.0)
        elif k == "x": # Backward
            self.set_wheel_speed(-500.0, -500.0)
        elif k == "a": # Turn Left
            self.set_wheel_speed(-50.0, 50.0)
        elif k == "d": # Turn Right
            self.set_wheel_speed(500.0, -500.0)
        elif k == "s": # Stop
            self.set_wheel_speed(0.0, 0.0)

    def on_release(self, key):
        pass

    # ----------------------------------------------------
    # Ready pose interpolation
    # ---------------------------------------------------
    def start_ready_motion(self, steps=300):
        self.ready_steps = steps
        self.ready_step_count = 0
        self.ready_active = True

        self.start_qpos = self.data.qpos.copy()
        self.ready_qpos = self.data.qpos.copy()

        for idx, angle in zip(self.idx_torso, self.ready_torso):
            self.ready_qpos[idx] = angle
        for idx, angle in zip(self.idx_right, self.ready_right):
            self.ready_qpos[idx] = angle
        for idx, angle in zip(self.idx_left, self.ready_left):
            self.ready_qpos[idx] = angle

    def update_ready_motion(self, kp=200, kd=10):
        alpha = self.ready_step_count / self.ready_steps
        target = (1 - alpha) * self.start_qpos + alpha * self.ready_qpos

        ctrl = self.data.ctrl
        for idx, act in zip(self.idx_torso, self.act_torso):
            ctrl[act] = target[idx]
        for idx, act in zip(self.idx_right, self.act_right):
            ctrl[act] = target[idx]
        for idx, act in zip(self.idx_left, self.act_left):
            ctrl[act] = target[idx]

        self.ready_step_count += 1
        if self.ready_step_count >= self.ready_steps:
            self.ready_active = False

    def start_zero_motion(self, steps=300):
        self.zero_active = True
        self.ready_active = False
        self.ready_steps = steps
        self.ready_step_count = 0

        self.start_qpos = self.data.qpos.copy()
        self.zero_qpos = self.zero_pose.copy()

    def update_zero_motion(self):
        alpha = self.ready_step_count / self.ready_steps
        target = (1 - alpha) * self.start_qpos + alpha * self.zero_qpos

        ctrl = self.data.ctrl
        for idx, act in zip(self.idx_torso, self.act_torso):
            if act is not None: ctrl[act] = target[idx]
        for idx, act in zip(self.idx_right, self.act_right):
            if act is not None: ctrl[act] = target[idx]
        for idx, act in zip(self.idx_left, self.act_left):
            if act is not None: ctrl[act] = target[idx]

        self.ready_step_count += 1
        if self.ready_step_count >= self.ready_steps:
            self.zero_active = False

    def update(self):
        if self.ready_active:
            self.update_ready_motion()
        elif self.zero_active:
            self.update_zero_motion()