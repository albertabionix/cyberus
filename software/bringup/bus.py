"""Hiwonder Bus Servo Controller protocol: 55 55 LEN CMD PARAMS, no checksum, 9600 baud.
Positions are servo counts, 0 to 1000 over 240 deg. Reads can return values outside that
range when a servo sits past its commandable window."""
import struct
import threading
import time

MOVE, BATTERY, UNLOAD, READ = 3, 15, 20, 21


def frame(cmd, params=b""):
    return bytes([0x55, 0x55, len(params) + 2, cmd]) + bytes(params)


def move_frame(targets, ms):
    p = bytes([len(targets)]) + struct.pack("<H", int(ms))
    for sid, c in targets.items():
        p += bytes([sid]) + struct.pack("<H", int(max(0, min(1000, round(c)))))
    return frame(MOVE, p)


def parse(buf, cmd):
    """Params of the first complete frame with this cmd, or None."""
    i = 0
    while True:
        i = buf.find(b"\x55\x55", i)
        if i < 0 or len(buf) < i + 4 or len(buf) < i + 2 + buf[i + 2]:
            return None
        n = buf[i + 2]
        if buf[i + 3] == cmd:
            return bytes(buf[i + 4:i + 2 + n])
        i += 2


class Bus:
    simulated = False

    def __init__(self, port, baud):
        import serial
        self.ser = serial.Serial(port, baud, timeout=0.02)
        self.lock = threading.RLock()
        self.torque = set()          # IDs we last commanded (servos have no torque-state read here)

    def _ask(self, f, cmd, timeout=0.6):
        with self.lock:
            return self._ask_locked(f, cmd, timeout)

    def _ask_locked(self, f, cmd, timeout):
        self.ser.reset_input_buffer()
        self.ser.write(f)
        self.ser.flush()
        buf, t0 = bytearray(), time.monotonic()
        while time.monotonic() - t0 < timeout:
            buf += self.ser.read(64)
            p = parse(buf, cmd)
            if p is not None:
                return p
        return None

    def move(self, targets, ms):
        f = move_frame(targets, ms)
        with self.lock:
            if self.ser.out_waiting > len(f) // 2:   # last frame still sending: drop this one
                return
            self.ser.write(f)
            self.torque.update(targets)

    def unload(self, ids):
        with self.lock:
            self.ser.write(frame(UNLOAD, bytes([len(ids)] + list(ids))))
            self.ser.flush()
            self.torque.difference_update(ids)

    def read(self, ids):
        """dict id -> count for the servos that answered."""
        p = self._ask(frame(READ, bytes([len(ids)] + list(ids))), READ)
        if not p:
            return {}
        return {p[1 + 3 * k]: struct.unpack("<h", p[2 + 3 * k:4 + 3 * k])[0] for k in range(p[0])}

    def battery_mv(self):
        p = self._ask(frame(BATTERY), BATTERY)
        return struct.unpack("<H", p[:2])[0] if p and len(p) >= 2 else None


class MockBus:
    """Servos that reach their target instantly. For selftest.py and --dry."""
    simulated = True

    def __init__(self, pos):
        self.pos, self.log, self.torque = dict(pos), [], set()

    def move(self, targets, ms):
        self.pos.update({s: round(c) for s, c in targets.items()})
        self.torque.update(targets)
        self.log.append(dict(targets))

    def unload(self, ids):
        self.torque.difference_update(ids)
        self.log.append("unload")

    def read(self, ids):
        return {s: self.pos[s] for s in ids if s in self.pos}

    def battery_mv(self):
        return 11800
