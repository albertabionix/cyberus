"""The bring-up control page as a ROS 2 node.

Serves the same page as web.py, but every button and the drag pad go through ROS: /cmd_vel for walking
and the cyberus/* services for Stand, Trot, Sit, E-STOP and the gait choice. It never touches the servo
bus, so the motor jog and calibration panels are off here. Use web.py for those.
"""
import json
import os
import sys
import time
import threading
from http.server import ThreadingHTTPServer

import rclpy
from geometry_msgs.msg import Twist
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import String
from std_srvs.srv import SetBool, Trigger

ONLY_WEB = "not available under ROS 2: stop this and run web.py"


class RobotClient(Node):
    """Stands in for the Robot object that web.make_handler expects."""
    vy = 0.0                        # tells the page this robot takes a sideways command
    state = "ROS"                   # never IDLE, so the page does not ask for servo readouts

    def __init__(self):
        super().__init__("cyberus_web_teleop")
        self.code_dir = os.path.expanduser(self.declare_parameter("code_dir", "~/cyberus-bringup").value)
        self.port = self.declare_parameter("port", 8080).value
        self.pub = self.create_publisher(Twist, "cmd_vel", 1)
        self.act = {n: self.create_client(Trigger, f"cyberus/{n}") for n in ("stand", "trot", "sit", "estop")}
        self.pose = self.create_publisher(String, "cyberus/pose", 10)
        self.gait = self.create_client(SetBool, "cyberus/use_policy")
        self.last, self.t = None, 0.0
        self.create_subscription(String, "cyberus/status", self._on_status, 10)

    def _on_status(self, m):
        self.last, self.t = json.loads(m.data), time.monotonic()

    def status(self):
        if self.last is None or time.monotonic() - self.t > 1.0:
            return {"state": "OFFLINE", "msg": "controller node is not running", "calibrated": False,
                    "trot": None, "batt": None, "gait": "rl", "rl_ok": False}
        return self.last

    def set_cmd(self, vx, wz, vy=0.0):
        m = Twist()
        m.linear.x, m.linear.y, m.angular.z = float(vx), float(vy), float(wz)
        self.pub.publish(m)

    def request(self, name):
        if name.startswith("pose:"):
            return self.pose.publish(String(data=name[5:]))
        if not self.act[name].service_is_ready():
            raise ValueError("controller node is not running")
        self.act[name].call_async(Trigger.Request())

    def set_gait(self, gait):
        if gait not in ("rl", "open"):
            raise ValueError(f"unknown gait {gait!r}")
        if not self.gait.service_is_ready():
            raise ValueError("controller node is not running")
        done = threading.Event()
        f = self.gait.call_async(SetBool.Request(data=gait == "rl"))
        f.add_done_callback(lambda _: done.set())
        if not done.wait(1.0):
            raise ValueError("no answer from the controller node")
        if not f.result().success:
            raise ValueError(f.result().message)


class NoPanel:
    def status(self):
        return {"error": ONLY_WEB}

    def _refuse(self, *_):
        raise ValueError(ONLY_WEB)

    start = next = cancel = jog = torque = _refuse


def main():
    rclpy.init()
    node = RobotClient()
    sys.path.insert(0, node.code_dir)
    import config as BC
    import web
    server = ThreadingHTTPServer((BC.WEB_HOST, node.port), web.make_handler(node, NoPanel(), NoPanel()))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    node.get_logger().info(f"control page on port {node.port}")
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
