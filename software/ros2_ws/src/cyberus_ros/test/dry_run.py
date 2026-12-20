"""End-to-end check against a dry launch (no hardware). Start the launch with dry:=true first.

  ROS_LOCALHOST_ONLY=1 python3 dry_run.py [web port]
"""
import json
import sys
import time
import urllib.error
import urllib.request

import rclpy
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import String
from std_srvs.srv import SetBool, Trigger

PORT = sys.argv[1] if len(sys.argv) > 1 else "8080"
rclpy.init()
n = rclpy.create_node("cyberus_dry_run")
seen = {"status": {}, "joints": [], "imu": None}
n.create_subscription(String, "cyberus/status", lambda m: seen.update(status=json.loads(m.data)), 10)
n.create_subscription(JointState, "joint_commands", lambda m: seen["joints"].append((time.monotonic(), m)), 50)
n.create_subscription(Imu, "imu/data", lambda m: seen.update(imu=m), 10)
pub = n.create_publisher(Twist, "cmd_vel", 1)


def call(typ, name, req):
    c = n.create_client(typ, f"cyberus/{name}")
    assert c.wait_for_service(timeout_sec=10), f"no service {name}"
    f = c.call_async(req)
    rclpy.spin_until_future_complete(n, f, timeout_sec=3)
    return f.result()


def spin(sec, vx=None, until=None, vy=0.0):
    t0 = nxt = time.monotonic()
    while time.monotonic() - t0 < sec:
        if vx is not None and time.monotonic() >= nxt:
            m = Twist()
            m.linear.x, m.linear.y = vx, vy
            pub.publish(m)
            nxt += 0.1
        rclpy.spin_once(n, timeout_sec=0.02)
        if until and seen["status"].get("state") == until:
            return True
    return until is None


def post(path, body):
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(body).encode(), method="POST")
    try:
        return urllib.request.urlopen(r, timeout=3).status
    except urllib.error.HTTPError as e:
        return e.code


def check(what, ok):
    print(("PASS  " if ok else "FAIL  ") + what, "" if ok else seen["status"], flush=True)
    if not ok:
        sys.exit(1)


check("controller comes up idle", spin(15, until="IDLE"))
call(Trigger, "trot", Trigger.Request())
spin(0.6)
check("trot is refused while idle", seen["status"]["state"] == "IDLE")
call(Trigger, "stand", Trigger.Request())
check("stand service stands the robot", spin(10, until="STAND"))
call(Trigger, "trot", Trigger.Request())
spin(0.6)
check("trot is refused without a /cmd_vel heartbeat", seen["status"]["state"] == "STAND")
spin(0.5, vx=0.0)
call(Trigger, "trot", Trigger.Request())
check("trot service starts the policy", spin(2, vx=0.0, until="POLICY"))
seen["joints"].clear()
spin(4, vx=0.1)
js = seen["joints"]
check("12 joints published at about 20 Hz", len(js[-1][1].name) == 12 and 70 <= len(js) <= 90)
check("the legs move", max(m.position[1] for _, m in js) - min(m.position[1] for _, m in js) > 0.1)
seen["joints"].clear()
spin(3, vx=0.0, vy=0.08)
hip = [m.position[0] for _, m in seen["joints"]]
check("a sideways command swings the hips", max(hip) - min(hip) > 0.12)
check("gait switch is refused while trotting", not call(SetBool, "use_policy", SetBool.Request(data=False)).success)
check("level IMU reads level", abs(seen["imu"].orientation.w - 1) < 1e-6)
m = Twist(); m.linear.x = float("nan"); pub.publish(m)
spin(0.3, vx=0.1)
check("a NaN command is ignored", seen["status"]["state"] == "POLICY")
check("losing /cmd_vel stops the trot and stands", spin(6, until="STAND"))
spin(0.5, vx=0.0)
call(Trigger, "trot", Trigger.Request())
spin(2, vx=0.0, until="POLICY")
call(Trigger, "estop", Trigger.Request())
check("estop service cuts torque mid-trot", spin(1, until="IDLE") and "E-STOP" in seen["status"]["msg"])

check("web page loads", urllib.request.urlopen(f"http://127.0.0.1:{PORT}/", timeout=3).status == 200)
check("web Stand works through ROS", post("/action", {"name": "stand"}) == 200 and spin(10, until="STAND"))
post("/cmd", {"vx": 0.0, "wz": 0.0}); spin(0.1)
post("/action", {"name": "trot"})
for _ in range(10):
    post("/cmd", {"vx": 0.05, "wz": 0.0}); spin(0.1)
check("web Trot and drag pad work through ROS", seen["status"]["state"] == "POLICY")
check("web E-STOP works through ROS", post("/torque", {"on": False}) == 200 and spin(1, until="IDLE"))
check("motor jog is refused", post("/jog", {"id": 1, "delta": 5}) == 400)

call(Trigger, "stand", Trigger.Request())
spin(10, until="STAND")
cfg = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/config", timeout=3))
bad = []
for name in cfg["poses"]:
    post("/action", {"name": "pose:" + name})
    t0 = time.monotonic()
    while seen["status"].get("pose") != name and time.monotonic() - t0 < 4:
        spin(0.05)
    if seen["status"].get("pose") != name:
        bad.append(name)
check(f"all {len(cfg['poses'])} poses are reached, one after another {bad}", not bad and len(cfg["poses"]) == 8)
check("an unknown pose is refused", post("/action", {"name": "pose:Backflip"}) == 400)
spin(0.5, vx=0.1)
check("a walk command is ignored while posing", seen["status"]["state"] == "POSE")
call(Trigger, "trot", Trigger.Request())
check("trot from a pose returns to the stand first, then walks", spin(5, vx=0.0, until="POLICY"))
spin(1, vx=0.1)
call(Trigger, "trot", Trigger.Request())
spin(3, vx=0.1)
check("stop works while a direction is still held", seen["status"]["state"] == "STAND")
spin(0.3, vx=0.0)
check("letting go and asking again walks", spin(2, vx=0.1, until="POLICY"))
call(Trigger, "estop", Trigger.Request())
check("estop after poses", spin(1, until="IDLE"))
print("ALL OK")
