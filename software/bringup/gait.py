"""Open-loop diagonal trot. Pairs FL+RR (phase 0) and FR+RL (phase 0.5), duty 0.5.
Stance: foot moves from +S/2 to -S/2 on the ground. Swing: cosine back, half-sine lift.
Stride per leg S = v_leg * duty / f, with v_leg = vx -/+ wz * track/2 for left/right."""
import math

import config as C

PHASE = {"FL": 0.0, "RR": 0.0, "FR": 0.5, "RL": 0.5}
LEFT = ("FL", "RL")
DUTY = 0.5


def _swing_x(s, r=None):
    """0..1 over the swing with a trapezoidal velocity profile (ramps r at each end)."""
    r = C.SWING_RAMP if r is None else r
    vp = 1.0 / (1.0 - r)
    if s < r:
        return vp * s * s / (2 * r)
    if s < 1 - r:
        return vp * (r / 2 + s - r)
    return 1 - vp * (1 - s) ** 2 / (2 * r)


def _ramp(x, target, rate, dt):
    step = rate * dt
    return target if abs(target - x) <= step else x + math.copysign(step, target - x)


class Trot:
    def __init__(self):
        self.phase, self.vx, self.wz, self.t = 0.0, 0.0, 0.0, 0.0
        self.stopping = False
        self.done = False
        self.strides = {}

    def step(self, dt, vx, wz):
        """Returns leg -> (dx_forward_mm, dz_up_mm)."""
        if self.stopping:
            vx = wz = 0.0
        self.vx = _ramp(self.vx, min(max(vx, C.VX_MIN), C.VX_MAX), C.ACC_V, dt)
        self.wz = _ramp(self.wz, min(max(wz, -C.WZ_MAX), C.WZ_MAX), C.ACC_W, dt)
        self.t += dt
        lift = C.LIFT * min(1.0, self.t / 0.5)

        # stop exactly on a pair touchdown, so all four feet are down
        nxt = self.phase + C.FREQ * dt
        edge = 0.5 if self.phase < 0.5 else 1.0
        if self.stopping and nxt >= edge and abs(self.vx) < 1e-3 and abs(self.wz) < 1e-3:
            self.phase, self.done = edge % 1.0, True
        else:
            self.phase = nxt % 1.0

        out = {}
        self.strides = {}
        for leg, off in PHASE.items():
            v = self.vx + (-1 if leg in LEFT else 1) * self.wz * C.TRACK / 2000.0
            S = max(-C.STRIDE_MAX, min(C.STRIDE_MAX, 1000.0 * v * DUTY / C.FREQ))
            self.strides[leg] = S
            p = (self.phase + off) % 1.0
            if p < DUTY:
                out[leg] = (S / 2 - S * p / DUTY, 0.0)
            else:
                s = (p - DUTY) / (1 - DUTY)
                out[leg] = (-S / 2 + S * _swing_x(s), lift * math.sin(math.pi * s))
        return out
