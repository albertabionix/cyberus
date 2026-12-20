"""Five-bar leg kinematics for Cyberus (MEC E 409 v4 linkage).

Leg frame L (same for all four legs):
  origin at O1 (the FORWARD pitch servo, arm 1), O2 = (50, 0) is the rear pitch servo,
  +x points to the REAR of the robot, +y points up, units mm.
Motor angles th1 (arm 1, O1->P1) and th2 (arm 2, O2->P2) are measured CCW from +x in this
frame, in radians, on the 175 to 380 deg branch used by leg_length_opt.py.
  th = 180 deg: arm points straight forward.   th = 270 deg: arm points straight down.
  th = 360 deg: arm points straight back.
Assembly branch: knee-down (P0 below the line P1-P2). Foot tip T on the foot plate,
P2 -> P0 -> T with the fixed angle ALPHA.

Geometry from the trot-figure kin.py (CAD pose from cyberus_cad_handoff.md 4.1).
"""
import math

R1, R2, R3, R4, R5 = 41.3, 63.9, 85.5, 76.9, 41.1
O1 = (0.0, 0.0)
O2 = (50.0, 0.0)
P1_CAD = (-36.72, -18.9)
P2_CAD = (103.92, -34.3)
P0_CAD = (34.18, -66.7)
T_CAD = (10.61, -100.37)
TH1_CAD = math.radians(207.24)
TH2_CAD = math.radians(327.54)

_a = (math.atan2(T_CAD[1] - P0_CAD[1], T_CAD[0] - P0_CAD[0])
      - math.atan2(P0_CAD[1] - P2_CAD[1], P0_CAD[0] - P2_CAD[0]))
ALPHA = (_a + math.pi) % (2 * math.pi) - math.pi  # about +30.1 deg

TH_MIN, TH_MAX = math.radians(175.0), math.radians(380.0)
MU_MIN = math.radians(25.0)  # minimum transmission angle at P0
SHAFT_CLR = 22.0             # non-motor link to motor shaft, mm
LINK_CLR = 8.0               # arm 1 to arm 2, mm


def fk(t1, t2):
    """Return (P1, P2, P0, T) as tuples, or None if the loop cannot close."""
    p1 = (O1[0] + R1 * math.cos(t1), O1[1] + R1 * math.sin(t1))
    p2 = (O2[0] + R2 * math.cos(t2), O2[1] + R2 * math.sin(t2))
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    L = math.hypot(dx, dy)
    if not (abs(R3 - R4) < L < R3 + R4):
        return None
    a = (R3 * R3 - R4 * R4 + L * L) / (2 * L)
    h = math.sqrt(max(R3 * R3 - a * a, 0.0))
    ex, ey = dx / L, dy / L
    nx, ny = -ey, ex
    p0 = (p1[0] + a * ex - h * nx, p1[1] + a * ey - h * ny)  # knee-down
    ang = math.atan2(p0[1] - p2[1], p0[0] - p2[0]) + ALPHA
    t = (p0[0] + R5 * math.cos(ang), p0[1] + R5 * math.sin(ang))
    return p1, p2, p0, t


def _pt_seg(p, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    d2 = dx * dx + dy * dy
    s = 0.0 if d2 < 1e-12 else max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / d2))
    return math.hypot(a[0] + s * dx - p[0], a[1] + s * dy - p[1])


def _seg_seg(a, b, c, d, n=9):
    return min(_pt_seg((a[0] + (b[0] - a[0]) * i / (n - 1), a[1] + (b[1] - a[1]) * i / (n - 1)), c, d)
               for i in range(n))


def check(t1, t2):
    """Validity rules from leg_length_opt.py. Returns (ok, reason)."""
    if not (TH_MIN <= t1 <= TH_MAX and TH_MIN <= t2 <= TH_MAX):
        return False, "motor angle outside 175 to 380 deg"
    j = fk(t1, t2)
    if j is None:
        return False, "loop cannot close"
    p1, p2, p0, t = j
    c = abs((p0[0] - p1[0]) * (p0[1] - p2[1]) - (p0[1] - p1[1]) * (p0[0] - p2[0]))
    if c / (R3 * R4) < math.sin(MU_MIN):
        return False, "transmission angle under 25 deg"
    if _seg_seg(O1, p1, O2, p2) < LINK_CLR:
        return False, "arm 1 and arm 2 too close"
    for a, b, shafts in ((O1, p1, (O2,)), (O2, p2, (O1,)), (p1, p0, (O1, O2)),
                         (p2, p0, (O1, O2)), (p0, t, (O1, O2))):
        for s in shafts:
            if _pt_seg(s, a, b) < SHAFT_CLR:
                return False, "link too close to a motor shaft"
    return True, ""


def foot(t1, t2):
    j = fk(t1, t2)
    return None if j is None else j[3]


def ik(target, q0, tol=0.02, iters=30, strict=True):
    """Damped Newton IK for foot tip T. Warm-start q0 = (t1, t2).
    strict: the result must pass the design rules in check(). Relaxed: the loop only has to close.
    Returns (t1, t2) or None."""
    t1, t2 = q0
    h = 1e-6
    for _ in range(iters):
        f = foot(t1, t2)
        if f is None:
            return None
        ex, ey = target[0] - f[0], target[1] - f[1]
        if math.hypot(ex, ey) < tol:
            if not strict:
                return (t1, t2)
            ok, _ = check(t1, t2)
            return (t1, t2) if ok else None
        fa, fb = foot(t1 + h, t2), foot(t1 - h, t2)
        fc, fd = foot(t1, t2 + h), foot(t1, t2 - h)
        if None in (fa, fb, fc, fd):
            return None
        j11, j21 = (fa[0] - fb[0]) / (2 * h), (fa[1] - fb[1]) / (2 * h)
        j12, j22 = (fc[0] - fd[0]) / (2 * h), (fc[1] - fd[1]) / (2 * h)
        det = j11 * j22 - j12 * j21
        if abs(det) < 1e-6:
            return None
        d1 = (j22 * ex - j12 * ey) / det
        d2 = (-j21 * ex + j11 * ey) / det
        step = math.hypot(d1, d2)
        if step > 0.2:  # damp large steps (rad)
            d1, d2 = d1 * 0.2 / step, d2 * 0.2 / step
        t1, t2 = t1 + d1, t2 + d2
    return None


def ik_path(start_q, goal, n, strict=True):
    """IK along a straight foot line from FK(start_q) to goal. Returns list of q or None."""
    s = foot(*start_q)
    if s is None:
        return None
    out, q = [], start_q
    for i in range(1, n + 1):
        u = i / n
        q = ik((s[0] + (goal[0] - s[0]) * u, s[1] + (goal[1] - s[1]) * u), q, strict=strict)
        if q is None:
            return None
        out.append(q)
    return out
