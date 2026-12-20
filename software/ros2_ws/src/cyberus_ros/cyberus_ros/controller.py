"""ROS 2 node that runs Cyberus. It owns the servo bus and the IMU.

The gait, policy, limits and E-stops are the bring-up code's own PolicyRobot (run_policy.py), imported
from code_dir and ticked at 20 Hz in the main thread. ROS callbacks run in a second thread and only
queue requests, as the web server's thread does in run_policy.py.

/cmd_vel is also the heartbeat: if it stops for 0.5 s the robot stops trotting and stands.
"""
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time

import rclpy
from geometry_msgs.msg import Twist
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import BatteryState, Imu, JointState
from std_msgs.msg import String
from std_srvs.srv import SetBool, Trigger

JOINTS = ("abad", "arm1", "arm2")


class Controller(Node):
    def __init__(self):
        super().__init__("cyberus_controller")
        self.code_dir = os.path.expanduser(self.declare_parameter("code_dir", "~/cyberus-bringup").value)
        self.dry = self.declare_parameter("dry", False).value
        self.no_imu = self.declare_parameter("no_imu", False).value
        self.gait = self.declare_parameter("gait", "rl").value
        self.log_dir = os.path.expanduser(self.declare_parameter("log_dir", "").value
                                          or os.path.join(self.code_dir, "logs"))
        self.robot = self.bus = self.att = None

    def connect(self):
        """Open the hardware (or the mock), then the ROS interface."""
        sys.path.insert(0, self.code_dir)
        import config as BC
        import run_policy as RP
        from bus import Bus, MockBus
        from joints import Joints, load_cal
        from policy_np import Policy
        self.BC = BC
        if self.gait not in ("rl", "open"):
            raise RuntimeError(f"gait must be rl or open, not {self.gait!r}")

        pol = Policy(os.path.join(self.code_dir, "policy.npz"))
        if pol.feedback or pol.meta["control_hz"] != BC.HZ:
            raise RuntimeError("policy.npz does not match the bring-up control loop")
        joints = Joints(load_cal())
        if self.dry:
            lie = {L: (0.0, *RP.K.ik(RP.R.foot(h=BC.LIE_H), (RP.K.TH1_CAD, RP.K.TH2_CAD))) for L in BC.LEGS}
            self.bus = MockBus({k: round(v) for k, v in joints.to_counts(lie).items()})
            self.att = RP.FakeAttitude()
        else:
            if subprocess.run(["systemctl", "is-active", "--quiet", "cyberus-web"]).returncode == 0:
                raise RuntimeError("cyberus-web is using the servo port: sudo systemctl stop cyberus-web")
            self.bus = Bus(BC.PORT, BC.BAUD)
            self.bus.ser.exclusive = True       # two controllers on one bus must not happen
            if self.no_imu:
                self.att = RP.FakeAttitude()
                self.get_logger().warning("no_imu: the tilt E-stop is off. Robot on a stand only.")
            else:
                try:
                    from icm20948 import Attitude
                    self.att = Attitude()
                except Exception as e:
                    self.get_logger().warning(f"no IMU ({e}): open-loop gait only")
        self.robot = RP.PolicyRobot(self.bus, joints, self.att, pol, log=self.get_logger().info,
                                    logdir=self.log_dir, gait=self.gait)

        self.pub_joint = self.create_publisher(JointState, "joint_commands", 10)
        self.pub_imu = self.create_publisher(Imu, "imu/data", 10)
        self.pub_batt = self.create_publisher(BatteryState, "battery_state", 10)
        self.pub_status = self.create_publisher(String, "cyberus/status", 10)
        self.create_subscription(Twist, "cmd_vel", self._on_cmd, 1)
        self.create_subscription(String, "cyberus/pose", self._on_pose, 10)
        for name in ("stand", "trot", "sit", "estop"):
            self.create_service(Trigger, f"cyberus/{name}", lambda q, r, n=name: self._on_request(n, r))
        self.create_service(SetBool, "cyberus/use_policy", self._on_gait)
        self.create_timer(0.05, self._publish_motion)
        self.create_timer(0.2, self._publish_status)

    # ---- commands in
    def _on_cmd(self, m):
        v = (m.linear.x, m.angular.z) + ((m.linear.y,) if hasattr(self.robot, "vy") else ())
        if all(math.isfinite(x) for x in v):
            self.robot.set_cmd(*v)          # the robot code clamps them

    def _on_pose(self, m):
        from poses import POSES
        if m.data in POSES:
            self.robot.request(f"pose:{m.data}")
        else:
            self.get_logger().warning(f"no pose {m.data!r}, choose from {list(POSES)}")

    def _on_request(self, name, res):
        self.robot.request(name)
        res.success, res.message = True, f"{name} requested, see cyberus/status"
        return res

    def _on_gait(self, req, res):
        try:
            self.robot.set_gait("rl" if req.data else "open")
            res.success, res.message = True, self.robot.msg
        except ValueError as e:
            res.success, res.message = False, str(e)
        return res

    # ---- state out
    def _publish_motion(self):
        now = self.get_clock().now().to_msg()
        pose = self.robot.pose
        if pose is not None and self.robot.state != "IDLE":
            # Commanded, not measured: the controller board is too slow to read the servos while walking.
            m = JointState()
            m.header.stamp = now
            m.name = [f"{leg}_{j}" for leg in pose for j in JOINTS]
            m.position = [float(v) for q in pose.values() for v in q]
            self.pub_joint.publish(m)
        if self.att is None:
            return
        g, w, age = self.att.get()
        if age > 0.1:
            return
        roll = math.atan2(-g[1], -g[2])
        pitch = math.asin(max(-1.0, min(1.0, float(g[0]))))
        cr, sr, cp, sp = math.cos(roll / 2), math.sin(roll / 2), math.cos(pitch / 2), math.sin(pitch / 2)
        m = Imu()
        m.header.stamp, m.header.frame_id = now, "base_link"
        o = m.orientation
        o.w, o.x, o.y, o.z = cr * cp, sr * cp, cr * sp, -sr * sp      # yaw is not observable, sent as 0
        m.orientation_covariance = [0.01, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 1e6]
        m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z = (float(v) for v in w)
        m.linear_acceleration_covariance[0] = -1.0                    # not provided
        self.pub_imu.publish(m)

    def _publish_status(self):
        s = self.robot.status()
        self.pub_status.publish(String(data=json.dumps(s)))
        if s["batt"] is not None:
            m = BatteryState()
            m.header.stamp = self.get_clock().now().to_msg()
            m.voltage, m.present = float(s["batt"]), True
            m.current = m.charge = m.capacity = m.design_capacity = m.percentage = math.nan
            self.pub_batt.publish(m)

    # ---- the control loop, in the main thread
    def run(self, stop):
        nxt, late = time.monotonic(), 0
        while not stop.is_set():
            try:
                self.robot.tick()
            except Exception as e:          # anything unexpected: torque off, stay up
                if self.robot.pc:
                    self.robot._stop_policy("error")
                self.robot.estop(f"error: {e}")
            nxt += self.robot.dt
            d = nxt - time.monotonic()
            if d > 0:
                stop.wait(d)
            else:
                late += 1
                if late % 20 == 1:
                    self.get_logger().warning(f"tick overran by {-d * 1000:.0f} ms ({late} so far)")
                nxt = time.monotonic()


def main():
    stop = threading.Event()
    for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, lambda *_: stop.set())
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)     # so torque goes off before ROS shuts down
    node, ex, code = Controller(), SingleThreadedExecutor(), 0
    spin = ros_error = None

    def ros_thread():
        nonlocal ros_error
        try:
            ex.spin()
        except Exception as e:              # without ROS there is no E-stop, so don't keep running
            ros_error = e
            stop.set()

    try:
        node.connect()
        ex.add_node(node)
        spin = threading.Thread(target=ros_thread, daemon=True)
        spin.start()
        node.get_logger().info(f"ready, gait {node.robot.gait}" + (" (dry run, no motors)" if node.dry else ""))
        node.run(stop)
        if ros_error:
            raise ros_error
    except Exception as e:
        node.get_logger().fatal(str(e))
        code = 1
    finally:
        if node.robot is not None:
            node.bus.unload(node.BC.IDS)
            node.get_logger().info("torque off")
        ex.shutdown()
        if spin:
            spin.join(1.0)
        node.destroy_node()
        rclpy.shutdown()
    sys.exit(code)


if __name__ == "__main__":
    main()
