"""Fusion export -> geometry.json: robot-frame rigid-body groups and leg linkage points.

Source: fusion_export.json, written by fusion_export.py from PETG Cyberus.

Frames
- Fusion: +x rearward, +y up, +z toward the robot's left.
- Robot (MuJoCo): X forward, Y left, Z up, metres. Origin at the torso CoM.
- Leg frame (shared with the bring-up package): origin O1 (front pitch axis), +x rearward, +y up, mm.
  Arm angles th1, th2 are measured from +x toward +y, so 180 deg points forward and 270 deg points down.

Mass corrections (the CAD is solid; the printed parts are not)
- Linkage and mount ratios from the leg mass estimate of 2026-12-09, chassis prints 0.85,
  TPU foot 0.61, Jetson placeholder rescaled to its 174 g spec, 80 g of wiring added to the torso.

  python geometry.py            reads fusion_export.json, writes geometry.json
"""
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
A = np.array([[-1.0, 0, 0], [0, 0, 1.0], [0, 1.0, 0]])  # Fusion -> robot axes

LEGS = {"FL": "leg-fl", "FR": "leg-fr", "RL": "leg-rl", "RR": "leg-rr"}

# printed-part mass ratio (printed / solid)
PRINT_RATIO = [
    ("dual-motor-mount", 0.71), ("hip-and-ab-ad-support-mount", 0.76), ("outboard-bracket", 0.70),
    ("foot-plate", 0.67), ("arm-2-plate", 0.63), ("arm-1-plate", 0.71), ("coupler", 0.78),
    ("pin-17x", 0.97), ("horn-adapter-plate", 0.97), ("foot-dome", 0.61),
]
CHASSIS_PRINT_RATIO = 0.85
JETSON_SPEC_KG = 0.174
WIRING_KG = 0.080

# which rigid group each leg part belongs to; small parts not listed go to the nearest anchor
GROUP_OF = [
    ("hip-and-ab-ad-support-mount", "torso"), ("servo-hiwonder-htd-45h", "torso"),
    ("dual-motor-mount", "abad"), ("outboard-bracket", "abad"), ("servo-hiwonder-hx-35hm", "abad"),
    ("horn-htd-45h", "abad"), ("horn-adapter-plate", "abad"), ("standoff-m3x25", "abad"),
    ("arm-1-plate", "arm1"), ("arm-2-plate", "arm2"), ("coupler", "coupler"),
    ("foot-plate", "foot"), ("foot-dome", "foot"),
]
ANCHORS = {"torso": "hip-and-ab-ad-support-mount", "abad": "dual-motor-mount", "arm1": "arm-1-plate",
           "arm2": "arm-2-plate", "coupler": "coupler", "foot": "foot-plate"}


def base(name):
    return re.sub(r":\d+$", "", name)


def ratio(path, material):
    parts = [base(p) for p in path.split("+")]
    leaf = parts[-1]
    if material == "PETG" or material.startswith("TPU"):
        for k, r in PRINT_RATIO:
            if leaf.startswith(k):
                return r
        if parts[0] == "chassis":
            return CHASSIS_PRINT_RATIO
        return 0.75
    return 1.0


def inertia_about_com(I6_origin, m, c):
    """Fusion moments about the origin (kg mm^2: Ixx Iyy Izz Ixy Iyz Ixz, tensor elements) -> about CoM."""
    ixx, iyy, izz, ixy, iyz, ixz = I6_origin
    I = np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]])
    c = np.asarray(c)
    return I - m * (np.dot(c, c) * np.eye(3) - np.outer(c, c))


class Acc:
    """Accumulates mass, first moment and inertia about the Fusion origin."""

    def __init__(self):
        self.m, self.s, self.I = 0.0, np.zeros(3), np.zeros((3, 3))

    def add(self, m, c, Ic):
        c = np.asarray(c)
        self.m += m
        self.s += m * c
        self.I += Ic + m * (np.dot(c, c) * np.eye(3) - np.outer(c, c))

    def result(self):
        c = self.s / self.m
        Ic = self.I - self.m * (np.dot(c, c) * np.eye(3) - np.outer(c, c))
        return self.m, c, Ic


def lines(cyls, leg, part):
    """Unique hole axes of one part: list of (point, axis, max radius)."""
    out = []
    for c in cyls:
        p = c["path"].split("+")
        if base(p[0]) != leg or len(p) != 2 or not base(p[1]).startswith(part):
            continue
        o, a = np.array(c["origin_mm"]), np.array(c["axis"])
        for L in out:
            if abs(abs(a @ L[1]) - 1) < 1e-6 and np.linalg.norm(np.cross(o - L[0], L[1])) < 0.05:
                L[2] = max(L[2], c["r_mm"])
                break
        else:
            out.append([o, a, c["r_mm"]])
    return out


def big(ls, rmin=8.0):
    return [L for L in ls if L[2] >= rmin]


def match(a, b):
    """The hole axis shared by two parts (same line)."""
    for La in a:
        for Lb in b:
            if np.linalg.norm(np.cross(La[0] - Lb[0], La[1])[:2]) < 0.05 and np.linalg.norm((La[0] - Lb[0])[:2]) < 0.05:
                return La[0]
    raise ValueError("no shared axis")


def main(src=os.path.join(HERE, "fusion_export.json"), dst=os.path.join(HERE, "geometry.json")):
    d = json.load(open(src))
    bodies, cyls = d["bodies"], d["cylinders"]

    # ---- linkage points per leg (Fusion mm). Pitch axes are along Fusion z, so points are (x, y).
    legs = {}
    for L, occ in LEGS.items():
        a1, a2 = big(lines(cyls, occ, "arm-1-plate")), big(lines(cyls, occ, "arm-2-plate"))
        cp, fp = big(lines(cyls, occ, "coupler")), lines(cyls, occ, "foot-plate")
        P1, P2, P0 = match(a1, cp), match(a2, big(fp)), match(cp, big(fp))
        O1 = [L_[0] for L_ in a1 if np.linalg.norm((L_[0] - P1)[:2]) > 1][0]
        O2 = [L_[0] for L_ in a2 if np.linalg.norm((L_[0] - P2)[:2]) > 1][0]
        tip = [L_ for L_ in fp if abs(L_[2] - 11.375) < 0.1]          # foot-plate tip semicircle r11.375 = T
        T = tip[0][0]
        horn = max(lines(cyls, occ, "horn-htd-45h"), key=lambda L_: L_[2])
        legs[L] = dict(O1=O1, O2=O2, P1=P1, P2=P2, P0=P0, T=T, abad_point=horn[0], abad_axis=horn[1])

    # ---- rigid groups and masses
    accs = {"torso": Acc()}
    for L in LEGS:
        for g in ("abad", "arm1", "arm2", "coupler", "foot"):
            accs[f"{L}_{g}"] = Acc()
    anchor_com = {}
    for b in bodies:
        p = b["path"].split("+")
        if base(p[0]) in LEGS.values() and len(p) == 2:
            for g, k in ANCHORS.items():
                if base(p[1]).startswith(k):
                    anchor_com[(base(p[0]), g)] = np.array(b["com_mm"])
    leg_of = {v: k for k, v in LEGS.items()}
    jet = [b for b in bodies if "jetson-orin-nano" in b["path"]]
    jet_scale = JETSON_SPEC_KG / sum(b["mass_kg"] for b in jet) if jet else 1.0
    log = {"printed_solid_kg": 0.0, "printed_kg": 0.0, "jetson_scale": jet_scale}
    for b in bodies:
        p = [base(x) for x in b["path"].split("+")]
        m0 = b["mass_kg"]
        r = ratio(b["path"], b["material"])
        if "jetson-orin-nano" in b["path"]:
            r = jet_scale
        if b["material"] == "PETG" or b["material"].startswith("TPU"):
            log["printed_solid_kg"] += m0
            log["printed_kg"] += m0 * r
        m = m0 * r
        c = np.array(b["com_mm"])
        Ic = inertia_about_com(b["I_origin_kgmm2"], m0, c) * r
        if p[0] == "chassis":
            accs["torso"].add(m, c, Ic)
            continue
        L = leg_of[p[0]]
        part = p[1]
        grp = None
        for k, g in GROUP_OF:
            if part.startswith(k):
                grp = g
                break
        if grp is None:  # fasteners, bearings, pins: nearest anchor CoM in this leg
            grp = min(ANCHORS, key=lambda g: np.linalg.norm(anchor_com[(p[0], g)] - c))
        accs["torso" if grp == "torso" else f"{L}_{grp}"].add(m, c, Ic)

    # wiring: a point mass at the torso CoM
    mt, ct, It = accs["torso"].result()
    accs["torso"].add(WIRING_KG, ct, np.zeros((3, 3)))

    # ---- robot frame: origin at the torso CoM
    mt, ct, It = accs["torso"].result()

    def R(p):  # Fusion mm point -> robot m
        return (A @ (np.asarray(p) - ct)) / 1000.0

    def RI(I):  # kg mm^2 -> kg m^2, rotated
        return (A @ I @ A.T) / 1e6

    groups = {}
    total = 0.0
    for name, acc in accs.items():
        m, c, I = acc.result()
        total += m
        groups[name] = dict(mass=m, com=R(c).tolist(), inertia=RI(I).tolist())

    out_legs = {}
    for L, g in legs.items():
        o1 = np.asarray(g["O1"])
        lf = {k: [float(g[k][0] - o1[0]), float(g[k][1] - o1[1])] for k in ("O1", "O2", "P1", "P2", "P0", "T")}
        # lateral (robot Y) of each linkage body: CoM of that group
        out_legs[L] = dict(
            leg_frame_mm=lf,
            O1=R(g["O1"]).tolist(), O2=R(g["O2"]).tolist(), P1=R(g["P1"]).tolist(), P2=R(g["P2"]).tolist(),
            P0=R(g["P0"]).tolist(), T=R(g["T"]).tolist(),
            abad_point=R(g["abad_point"]).tolist(), abad_axis=(A @ g["abad_axis"]).tolist(),
            y_arm1=groups[f"{L}_arm1"]["com"][1], y_arm2=groups[f"{L}_arm2"]["com"][1],
            y_coupler=groups[f"{L}_coupler"]["com"][1], y_foot=groups[f"{L}_foot"]["com"][1],
        )
    geo = dict(source=d["meta"], total_mass=total, mass_log=log, groups=groups, legs=out_legs,
               torso_com_fusion_mm=ct.tolist())
    json.dump(geo, open(dst, "w"), indent=1)
    print(f"total {total:.3f} kg  torso {groups['torso']['mass']:.3f} kg  "
          f"leg {sum(groups[f'FL_{g}']['mass'] for g in ('abad','arm1','arm2','coupler','foot')):.3f} kg (moving)")
    for L in LEGS:
        f = out_legs[L]["leg_frame_mm"]
        print(L, {k: [round(v, 2) for v in f[k]] for k in f})
    return geo


if __name__ == "__main__":
    main(*sys.argv[1:])
