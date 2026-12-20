"""Static poses: the feet stay where they are and the body moves over them.

A body offset is (height mm, roll deg, pitch deg, yaw deg) from the normal stand. Roll + lifts the left side,
pitch + lowers the nose, yaw + turns left. Every step of a move is checked against the linkage rules in
kinematics.py before anything is sent.
"""
import math

import numpy as np

import kinematics as K
import rlcfg as C
from trot import OUT

STAND = (0.0, 0.0, 0.0, 0.0)
POSES = {
    "Tall": (12.0, 0.0, 0.0, 0.0),
    "Crouch": (-24.0, 0.0, 0.0, 0.0),
    "Bow": (-2.0, 0.0, 8.0, 0.0),
    "Look up": (-2.0, 0.0, -9.0, 0.0),
    "Lean left": (-4.0, -8.0, 0.0, 0.0),
    "Lean right": (-4.0, 8.0, 0.0, 0.0),
    "Look left": (-4.0, 0.0, 0.0, 12.0),
    "Look right": (-4.0, 0.0, 0.0, -12.0),
}


def rotation(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = (f(math.radians(a)) for a in (roll, pitch, yaw) for f in (math.cos, math.sin))
    return (np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
            @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]))


def legs_for(tg, body, warm):
    """Joint pose {leg: (ab/ad, th1, th2)} for a body offset. warm: the previous pose. Raises ValueError."""
    feet = np.column_stack([tg.px, tg.py, np.full(4, -C.STAND_H - body[0])]) @ rotation(*body[1:])
    out = {}
    for i, leg in enumerate(C.LEGS):
        y = OUT[i] * feet[i, 1] - (abs(tg.py[i]) - tg.off)        # foot outboard of the ab/ad axis
        H = tg.drop - feet[i, 2]
        D = math.sqrt(y * y + H * H - tg.off ** 2)
        ab = math.atan2(y, H) - math.atan2(tg.off, D)
        q = K.ik((C.X0 - (feet[i, 0] - tg.px[i]), tg.drop - D), warm[leg][1:])
        if q is None or not C.ABAD_LIM[0] <= ab <= C.ABAD_LIM[1]:
            raise ValueError(f"{leg} cannot reach that pose")
        out[leg] = (ab, *q)
    return out


def plan(tg, start, goal, pose, n):
    """n joint poses from body offset start to goal, easing in and out."""
    seq = []
    for k in range(1, n + 1):
        u = (1 - math.cos(math.pi * k / n)) / 2
        pose = legs_for(tg, [a + (b - a) * u for a, b in zip(start, goal)], pose)
        seq.append(pose)
    return seq
