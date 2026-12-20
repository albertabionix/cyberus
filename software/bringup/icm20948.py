"""ICM-20948 reader and attitude filter for the Jetson. Standard library only (I2C through /dev/i2c-N).

  python3 icm20948.py            print raw readings (checks wiring)
  python3 icm20948.py cal        mounting calibration: writes imu_cal.json (robot level, then nose down)

Gyro +-500 dps, accelerometer +-4 g, both low-pass filtered on chip. The filter keeps the gravity
direction in the robot body frame (X forward, Y left, Z up), the same quantity the policy saw in training.
"""
import fcntl
import json
import os
import struct
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CAL_FILE = os.path.join(HERE, "imu_cal.json")
I2C_BUS = 7            # Jetson Orin Nano header pins 3/5. Check with: sudo i2cdetect -y -r 7
ADDR = (0x68, 0x69)    # AD0 low / high
I2C_SLAVE = 0x0703

BANK_SEL, WHO_AM_I, PWR_MGMT_1, PWR_MGMT_2 = 0x7F, 0x00, 0x06, 0x07
ACCEL_XOUT_H = 0x2D    # bank 0, then GYRO_XOUT_H at 0x33
GYRO_CONFIG_1, ACCEL_CONFIG = 0x01, 0x14  # bank 2
GYRO_LSB = 65.5        # LSB per deg/s at +-500 dps
ACC_LSB = 8192.0       # LSB per g at +-4 g


class ICM20948:
    def __init__(self, bus=I2C_BUS, addr=None):
        self.fd = os.open(f"/dev/i2c-{bus}", os.O_RDWR)
        for a in ((addr,) if addr else ADDR):
            fcntl.ioctl(self.fd, I2C_SLAVE, a)
            try:
                self._bank(0)
                if self._rd(WHO_AM_I, 1)[0] == 0xEA:
                    self.addr = a
                    break
            except OSError:
                continue
        else:
            raise RuntimeError(f"no ICM-20948 on /dev/i2c-{bus} at {[hex(a) for a in ADDR]}")
        self._wr(PWR_MGMT_1, 0x80)                    # reset
        time.sleep(0.05)
        self._wr(PWR_MGMT_1, 0x01)                    # wake, best clock
        self._wr(PWR_MGMT_2, 0x00)                    # accel and gyro on
        time.sleep(0.02)
        self._bank(2)
        self._wr(GYRO_CONFIG_1, (3 << 3) | (1 << 1) | 1)  # DLPF 51 Hz, +-500 dps
        self._wr(ACCEL_CONFIG, (3 << 3) | (1 << 1) | 1)   # DLPF 50 Hz, +-4 g
        self._bank(0)

    def _bank(self, b):
        self._wr(BANK_SEL, b << 4)

    def _wr(self, reg, val):
        os.write(self.fd, bytes([reg, val]))

    def _rd(self, reg, n):
        os.write(self.fd, bytes([reg]))
        return os.read(self.fd, n)

    def read(self):
        """-> accel (g), gyro (rad/s), both in the IMU's own axes."""
        raw = struct.unpack(">6h", self._rd(ACCEL_XOUT_H, 12))
        acc = np.array(raw[:3]) / ACC_LSB
        gyro = np.radians(np.array(raw[3:]) / GYRO_LSB)
        return acc, gyro


def load_cal():
    if not os.path.exists(CAL_FILE):
        raise RuntimeError("imu_cal.json missing: run  python3 icm20948.py cal")
    c = json.load(open(CAL_FILE))
    return np.array(c["R"]), np.array(c["gyro_bias"])


class Attitude:
    """Background thread at 200 Hz. get() -> (gravity direction in the body frame, body gyro rad/s, age s)."""

    def __init__(self, imu=None, tau=0.5, hz=200.0):
        self.imu = imu or ICM20948()
        self.R, self.bias = load_cal()
        self.tau, self.dt = tau, 1.0 / hz
        self.g = None
        self.w = np.zeros(3)
        self.t = 0.0
        self.lock = threading.Lock()
        self.err = None
        self.run = True
        threading.Thread(target=self._loop, daemon=True).start()
        t0 = time.monotonic()
        while self.g is None and time.monotonic() - t0 < 1.0:
            time.sleep(0.01)
        if self.g is None:
            raise RuntimeError(f"IMU not updating: {self.err}")

    def _loop(self):
        nxt = time.monotonic()
        last = nxt
        while self.run:
            try:
                acc, gyro = self.imu.read()
            except OSError as e:
                self.err = e
                time.sleep(0.01)
                continue
            now = time.monotonic()
            dt = min(0.05, now - last)
            last = now
            a = self.R @ acc                          # specific force, body frame (points up at rest)
            w = self.R @ gyro - self.bias
            g_acc = -a / max(np.linalg.norm(a), 1e-6)
            with self.lock:
                if self.g is None:
                    g = g_acc
                else:
                    g = self.g + np.cross(self.g, w) * dt     # world-fixed vector seen from a rotating body
                    k = dt / (self.tau + dt)
                    g = (1 - k) * g + k * g_acc
                self.g = g / np.linalg.norm(g)
                self.w, self.t = w, now
            nxt += self.dt
            time.sleep(max(0.0, nxt - time.monotonic()))
            if nxt < time.monotonic() - 0.1:
                nxt = time.monotonic()

    def get(self):
        with self.lock:
            return self.g.copy(), self.w.copy(), time.monotonic() - self.t

    def stop(self):
        self.run = False


def _mean(imu, seconds=2.0):
    A, G = [], []
    t0 = time.monotonic()
    while time.monotonic() - t0 < seconds:
        a, g = imu.read()
        A.append(a); G.append(g)
        time.sleep(0.005)
    return np.mean(A, 0), np.mean(G, 0), np.std(G, 0)


def calibrate():
    imu = ICM20948()
    print(f"ICM-20948 at 0x{imu.addr:02x}")
    input("1/2  Robot standing or lying LEVEL on the floor, not moving. Press Enter.")
    a1, gb, gs = _mean(imu)
    if np.any(gs > 0.02):
        print("  warning: gyro noisy, was the robot moving?")
    input("2/2  Lift the REAR of the robot about 20 deg (nose down), hold it still. Press Enter.")
    a2, _, _ = _mean(imu)
    z = a1 / np.linalg.norm(a1)                       # body up, in IMU axes
    y = np.cross(a2, a1)
    if np.linalg.norm(y) < 0.2:
        raise SystemExit("tilt too small, redo with about 20 deg")
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    R = np.stack([x, y, z])                           # rows: body axes in IMU coordinates
    bias = R @ gb
    tilt = np.degrees(np.arccos(np.clip(np.dot(a1, a2) / np.linalg.norm(a1) / np.linalg.norm(a2), -1, 1)))
    json.dump(dict(R=R.tolist(), gyro_bias=bias.tolist(), tilt_deg=tilt,
                   created=time.strftime("%Y-%m-%d %H:%M")), open(CAL_FILE, "w"), indent=1)
    print(f"saved {CAL_FILE}: tilt used {tilt:.1f} deg, gyro bias {np.round(bias, 4)} rad/s")
    print("check: python3 icm20948.py att   then tilt the robot nose down; gravity x should go positive")


if __name__ == "__main__":
    if sys.argv[1:] == ["cal"]:
        calibrate()
    elif sys.argv[1:] == ["att"]:
        att = Attitude()
        while True:
            g, w, age = att.get()
            print(f"gravity body {np.round(g, 3)}  gyro {np.round(w, 3)}  age {age * 1000:.0f} ms", end="\r")
            time.sleep(0.1)
    else:
        imu = ICM20948()
        print(f"ICM-20948 at 0x{imu.addr:02x} on /dev/i2c-{I2C_BUS}")
        while True:
            a, g = imu.read()
            print(f"accel g {np.round(a, 3)}  |a| {np.linalg.norm(a):.3f}   gyro rad/s {np.round(g, 3)}", end="\r")
            time.sleep(0.1)
