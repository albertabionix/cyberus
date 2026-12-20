"""geometry.json -> cyberus.xml (MuJoCo) and model_meta.json.

Tree per leg: torso -> abad (HTD-45H) -> arm1 (HX-35HM at O1) -> coupler
                                       -> arm2 (HX-35HM at O2) -> foot (plate + r20 dome)
The coupler-foot pin P0 closes the five-bar with a connect equality. qpos0 = CAD pose.
Joint angle conventions: pitch q = th - th_cad (rotation about +Y = counter-clockwise in the leg frame),
ab/ad q > 0 = foot outward (axis +X on the left legs, -X on the right legs).

  python build_model.py
"""
import json
import os

import numpy as np

import rlcfg as C
import legkin

HERE = os.path.dirname(os.path.abspath(__file__))


def f(v, n=6):
    return " ".join(f"{x:.{n}f}" for x in np.ravel(v))


def inertial(grp, origin):
    I = np.asarray(grp["inertia"])
    com = np.asarray(grp["com"]) - origin
    # fullinertia order: ixx iyy izz ixy ixz iyz
    full = [I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]]
    return f'<inertial pos="{f(com)}" mass="{grp["mass"]:.6f}" fullinertia="{f(full, 9)}"/>'


def xz(p2_mm, o1_world, y):
    """Leg-frame 2D point (mm, x rearward, y up, origin O1) -> robot-frame 3D point (m)."""
    return np.array([o1_world[0] - p2_mm[0] / 1000.0, y, o1_world[2] + p2_mm[1] / 1000.0])


def build(geometry=os.path.join(HERE, "geometry.json"), out=os.path.join(HERE, "cyberus.xml")):
    g = json.load(open(geometry))
    G = g["groups"]
    legs = legkin.load(geometry)
    pitch_servo = C.SERVO["HX-35HM"]
    abad_servo = C.SERVO["HTD-45H"]

    bodies, eqs, acts, sens = [], [], [], []
    meta = {"joints": [], "legs": {}}
    for L in C.LEGS:
        lg, kin = g["legs"][L], legs[L]
        P = lg["leg_frame_mm"]
        o1 = np.asarray(lg["O1"])
        ya1, ya2, yc, yf = lg["y_arm1"], lg["y_arm2"], lg["y_coupler"], lg["y_foot"]
        p_abad = np.asarray(lg["abad_point"])
        p_O1 = xz(P["O1"], o1, ya1)
        p_O2 = xz(P["O2"], o1, ya2)
        p_P1 = xz(P["P1"], o1, yc)
        p_P2 = xz(P["P2"], o1, yf)
        p_P0c = xz(P["P0"], o1, yc)
        p_T = xz(P["T"], o1, yf)
        ax = "1 0 0" if L in C.LEFT else "-1 0 0"
        lo1, hi1 = C.PITCH_LIM - kin.th1_cad
        lo2, hi2 = C.PITCH_LIM - kin.th2_cad
        alo, ahi = C.ABAD_LIM
        n = L.lower()
        vis = 'contype="0" conaffinity="0" group="1"'
        bodies.append(f"""
    <body name="{n}_abad" pos="{f(p_abad)}">
      {inertial(G[f'{L}_abad'], p_abad)}
      <joint name="{n}_abad" axis="{ax}" range="{alo:.4f} {ahi:.4f}" class="abad"/>
      <geom type="box" size="0.03 0.02 0.03" pos="{f((np.asarray(G[f'{L}_abad']['com']) - p_abad))}" {vis} rgba="0.9 0.9 0.9 1"/>
      <body name="{n}_arm1" pos="{f(p_O1 - p_abad)}">
        {inertial(G[f'{L}_arm1'], p_O1)}
        <joint name="{n}_th1" axis="0 1 0" range="{lo1:.4f} {hi1:.4f}" class="pitch"/>
        <geom type="capsule" fromto="0 0 0 {f(p_P1 - p_O1)}" size="0.006" {vis} rgba="1 1 1 1"/>
        <body name="{n}_coupler" pos="{f(p_P1 - p_O1)}">
          {inertial(G[f'{L}_coupler'], p_P1)}
          <joint name="{n}_cpl" axis="0 1 0" class="passive"/>
          <geom type="capsule" fromto="0 0 0 {f(p_P0c - p_P1)}" size="0.005" {vis} rgba="1 1 1 1"/>
        </body>
      </body>
      <body name="{n}_arm2" pos="{f(p_O2 - p_abad)}">
        {inertial(G[f'{L}_arm2'], p_O2)}
        <joint name="{n}_th2" axis="0 1 0" range="{lo2:.4f} {hi2:.4f}" class="pitch"/>
        <geom type="capsule" fromto="0 0 0 {f(p_P2 - p_O2)}" size="0.006" {vis} rgba="1 1 1 1"/>
        <body name="{n}_foot" pos="{f(p_P2 - p_O2)}">
          {inertial(G[f'{L}_foot'], p_P2)}
          <joint name="{n}_ft" axis="0 1 0" class="passive"/>
          <geom type="capsule" fromto="0 0 0 {f(p_T - p_P2)}" size="0.006" {vis} rgba="1 1 1 1"/>
          <geom name="{n}_foot" type="sphere" size="{C.FOOT_RADIUS}" pos="{f(p_T - p_P2)}" class="foot"/>
          <site name="{n}_toe" pos="{f(p_T - p_P2)}" size="{C.FOOT_RADIUS + 0.002}" rgba="0 0 0 0"/>
        </body>
      </body>
    </body>""")
        eqs.append(f'    <connect body1="{n}_coupler" body2="{n}_foot" anchor="{f(p_P0c - p_P1)}" solref="0.004 1"/>')
        for j, servo, kind in ((f"{n}_abad", abad_servo, "abad"), (f"{n}_th1", pitch_servo, "pitch"),
                               (f"{n}_th2", pitch_servo, "pitch")):
            t = servo["tau_stall"]
            acts.append(f'    <position name="{j}" joint="{j}" kp="{C.KP}" kv="{C.KV}" forcerange="{-t} {t}" '
                        f'ctrlrange="-3.14 3.14"/>')
            sens += [f'    <jointpos name="{j}_q" joint="{j}"/>', f'    <jointvel name="{j}_qd" joint="{j}"/>',
                     f'    <actuatorfrc name="{j}_tau" actuator="{j}"/>']
            meta["joints"].append(j)
        sens.append(f'    <touch name="{n}_touch" site="{n}_toe"/>')
        meta["legs"][L] = dict(th1_cad=kin.th1_cad, th2_cad=kin.th2_cad)

    b_pitch = pitch_servo["tau_stall"] / pitch_servo["omega0"]
    b_abad = abad_servo["tau_stall"] / abad_servo["omega0"]
    T = G["torso"]
    xml = f"""<mujoco model="cyberus">
  <!-- Generated by build_model.py from {g['source']['document']} (Fusion version {g['source']['version']},
       exported {g['source']['exported']}). Total mass {g['total_mass']:.3f} kg. Do not edit by hand. -->
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{C.SIM_DT}" integrator="implicitfast" cone="elliptic" impratio="10">
    <flag energy="disable"/>
  </option>
  <default>
    <joint armature="{C.ARMATURE}" frictionloss="{C.FRICTIONLOSS}"/>
    <default class="pitch"><joint damping="{b_pitch:.4f}"/></default>
    <default class="abad"><joint damping="{b_abad:.4f}"/></default>
    <default class="passive"><joint armature="0.0001" damping="0.001" frictionloss="0.002" limited="false"/></default>
    <default class="foot"><geom contype="1" conaffinity="0" friction="0.8 0.02 0.002" condim="3" priority="1"
      solref="0.005 1" solimp="0.9 0.95 0.001" rgba="0.1 0.1 0.1 1"/></default>
    <geom density="0"/>
  </default>
  <visual><global offwidth="1280" offheight="720"/></visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.82 0.82 0.82" rgb2="0.74 0.74 0.74" width="512" height="512"/>
    <material name="grid" texture="grid" texrepeat="8 8"/>
  </asset>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1" directional="true"/>
    <geom name="floor" type="plane" size="0 0 0.05" material="grid" contype="1" conaffinity="1" friction="0.1 0.005 0.0001"/>
    <body name="torso" pos="0 0 0.2">
      <freejoint name="root"/>
      {inertial(T, np.zeros(3))}
      <geom name="torso" type="box" size="0.112 0.07 0.048" pos="-0.012 0 0.007" contype="1" conaffinity="0" rgba="0.0 0.28 0.29 1"/>
      <site name="imu" pos="0 0 0" size="0.005"/>
{''.join(bodies)}
    </body>
  </worldbody>
  <contact>
    <exclude body1="torso" body2="fl_abad"/><exclude body1="torso" body2="fr_abad"/>
    <exclude body1="torso" body2="rl_abad"/><exclude body1="torso" body2="rr_abad"/>
  </contact>
  <equality>
{chr(10).join(eqs)}
  </equality>
  <actuator>
{chr(10).join(acts)}
  </actuator>
  <sensor>
    <gyro name="gyro" site="imu"/>
    <accelerometer name="accel" site="imu"/>
    <framequat name="quat" objtype="xbody" objname="torso"/>
    <velocimeter name="vel" site="imu"/>
    <framepos name="pos" objtype="xbody" objname="torso"/>
{chr(10).join(sens)}
  </sensor>
</mujoco>
"""
    open(out, "w").write(xml)
    json.dump(meta, open(os.path.join(HERE, "model_meta.json"), "w"), indent=1)
    return out


if __name__ == "__main__":
    import mujoco
    p = build()
    m = mujoco.MjModel.from_xml_path(p)
    print(f"{p}: nq {m.nq} nv {m.nv} nu {m.nu} neq {m.neq} nsensordata {m.nsensordata} "
          f"mass {sum(m.body_mass):.3f} kg")
