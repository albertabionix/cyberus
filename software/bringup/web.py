"""Run the robot with the web control page.

  python3 web.py      then open http://192.168.55.1:8080 (USB link) or http://<Jetson Wi-Fi IP>:8080

Works before calibration (motor panel only). Stand and trot need calibration.json:
calibrate from the page (Calibration panel, Start calibration) or with calibrate.py.
Ctrl-C: torque off and exit (press Sit first to lower the robot gently).
"""
import glob
import json
import os
import signal
import socket
import struct
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import config as C
from bus import Bus
from joints import Joints, load_cal
from calib_web import CalWizard
from manual import Manual
from poses import POSES
from robot import Robot

HERE = os.path.dirname(os.path.abspath(__file__))
PAGE = os.path.join(HERE, "static", "index.html")
POSE_SVG = os.path.join(HERE, "docs", "leg-calibration-pose.svg")


def link_name(ip):
    """How a browser reached this address of ours: USB, Wi-Fi, Ethernet, local, or None if unknown."""
    if ip.startswith("127."):
        return "local"
    if ip.startswith("192.168.55."):            # the Jetson's USB device network
        return "USB"
    try:
        import fcntl                            # Linux only
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            for _, name in socket.if_nameindex():
                try:
                    r = fcntl.ioctl(s, 0x8915, struct.pack("256s", name.encode()[:15]))     # SIOCGIFADDR
                except OSError:                 # no address on this one
                    continue
                if socket.inet_ntoa(r[20:24]) == ip:
                    return "Wi-Fi" if name.startswith("wl") else "Ethernet" if name.startswith("e") else None
    except (ImportError, OSError):
        pass
    return None


def make_handler(robot, manual, calib=None):
    calib = calib or CalWizard(robot, manual)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _reply(self, code, body, ctype="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def setup(self):
            super().setup()
            self.via = link_name(self.connection.getsockname()[0])

        def _status(self):
            return self._reply(200, {**robot.status(), "via": self.via})

        def do_GET(self):
            if self.path == "/":
                with open(PAGE, "rb") as f:
                    return self._reply(200, f.read(), "text/html")
            if self.path == "/status":
                return self._status()
            if self.path == "/calib":
                return self._reply(200, calib.status())
            if self.path == "/pose.svg" and os.path.exists(POSE_SVG):
                with open(POSE_SVG, "rb") as f:
                    return self._reply(200, f.read(), "image/svg+xml")
            if self.path == "/config":
                return self._reply(200, {"vx_max": C.VX_MAX, "vx_min": C.VX_MIN, "wz_max": C.WZ_MAX, "vy_max": 0.08 if hasattr(robot, "vy") else 0,
                                         "poses": list(POSES) if hasattr(robot, "vy") else [],
                                         "freq": C.FREQ, "stride_max": C.STRIDE_MAX})
            if self.path == "/servos":
                if robot.state != "IDLE":
                    return self._reply(409, {"error": "motor readout only while idle"})
                return self._reply(200, manual.read_all())
            self._reply(404, {"error": "not found"})

        def do_POST(self):
            try:
                d = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                if self.path == "/cmd":
                    vy = (d.get("vy", 0.0),) if hasattr(robot, "vy") else ()      # only the RL gait walks sideways
                    robot.set_cmd(d.get("vx", 0.0), d.get("wz", 0.0), *vy)
                elif self.path == "/action" and d.get("name") in ("stand", "sit", "trot", "estop"):
                    robot.request(d["name"])
                elif self.path == "/action" and str(d.get("name")).startswith("pose:") and d["name"][5:] in POSES:
                    robot.request(d["name"])
                elif self.path == "/calib":
                    op = d.get("op")
                    if op == "start":
                        calib.start(d.get("legs"))
                    elif op == "next":
                        calib.next()
                    elif op == "cancel":
                        calib.cancel()
                    else:
                        raise ValueError(f"unknown calibration step {op!r}")
                    return self._reply(200, calib.status())
                elif self.path == "/gait":
                    if not hasattr(robot, "set_gait"):
                        raise ValueError("this server has only the open-loop gait: run run_policy.py for the RL policy")
                    robot.set_gait(d.get("gait"))
                elif self.path == "/jog":
                    manual.jog(int(d["id"]), int(d["delta"]))
                elif self.path == "/torque":
                    sid = d.get("id")
                    if not d["on"] and sid is None:
                        robot.request("estop")          # all off: same as E-stop in any state
                    else:
                        skipped = manual.torque(bool(d["on"]), None if sid is None else int(sid))
                        if skipped:
                            return self._reply(200, {"warning": f"not switched on (no reply or outside 0..1000): {skipped}"})
                else:
                    return self._reply(400, {"error": "unknown request"})
            except (ValueError, KeyError, json.JSONDecodeError) as e:
                return self._reply(400, {"error": str(e)})
            self._status()

    return Handler


def main():
    bus = Bus(C.PORT, C.BAUD)
    joints = Joints(load_cal()) if os.path.exists(C.CAL_FILE) else None
    if joints is None:
        print("no calibration.json: motor panel only. Calibrate from the page before standing.")
    robot = Robot(bus, joints)
    server = ThreadingHTTPServer((C.WEB_HOST, C.WEB_PORT), make_handler(robot, Manual(bus, joints, robot)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"control page on port {C.WEB_PORT}. Ctrl-C for torque off and exit.")

    def stop(*_):
        bus.unload(C.IDS)
        print("\ntorque off")
        sys.exit(0)

    for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, stop)

    here = os.path.dirname(os.path.abspath(__file__))
    code_time = lambda: max(os.path.getmtime(f) for f in glob.glob(os.path.join(here, "*.py")))
    started, last_check = code_time(), 0.0
    nxt = time.monotonic()
    while True:
        now = time.monotonic()
        if now - last_check > 1.0:
            last_check = now
            if robot.state == "IDLE" and code_time() != started:
                print("code changed: restarting")
                bus.unload(C.IDS)
                server.server_close()
                os.execv(sys.executable, [sys.executable] + sys.argv)
        try:
            robot.tick()
        except Exception as e:  # anything unexpected: torque off, keep the page up
            robot.estop(f"error: {e}")
        nxt += robot.dt
        d = nxt - time.monotonic()
        if d > 0:
            time.sleep(d)
        else:
            nxt = time.monotonic()


if __name__ == "__main__":
    main()
