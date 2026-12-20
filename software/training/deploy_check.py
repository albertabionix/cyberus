"""End-to-end check of the Jetson runner against the simulator, before anything moves on the robot.

run_policy.PolicyRobot drives a simulated robot through the same path as on the Jetson: web-page commands ->
state machine -> policy -> calibration.json counts -> "bus". The bus converts counts back to joint angles
and feeds the simulator; the "IMU" reads the simulator. Stand, policy trot, stop and sit are exercised,
and the walking speed is compared with the command.

  python deploy_check.py                                 uses ../bringup and a synthetic calibration
  python deploy_check.py --cal ../bringup/calibration.json
                                                         uses the real calibration
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def synthetic_cal(legs):
    """Mirrored left/right signs, gait angles mid-window (as in the bring-up selftest)."""
    nominal = 1000.0 / 240.0
    cal = {}
    for leg, (ia, i1, i2) in legs.items():
        s = 1 if leg in ("FL", "RL") else -1
        cal[str(i1)] = {"ref": 500 - s * 25 * nominal, "ref_deg": 180.0, "sign": s, "k": nominal}
        cal[str(i2)] = {"ref": 500 + s * 30 * nominal, "ref_deg": 360.0, "sign": s, "k": nominal}
        cal[str(ia)] = {"ref": 500, "ref_deg": 0.0, "sign": -s, "k": nominal}
    return cal


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bringup", default=os.path.join(HERE, "..", "bringup"))
    ap.add_argument("--cal", default=None)
    ap.add_argument("--policy", default=os.path.join(HERE, "..", "bringup", "policy.npz"))
    ap.add_argument("--vx", type=float, default=0.12)
    ap.add_argument("--vy", type=float, default=0.0)
    ap.add_argument("--wz", type=float, default=0.0)
    ap.add_argument("--seconds", type=float, default=12.0)
    a = ap.parse_args()
    sys.path.insert(0, HERE)
    sys.path.insert(0, os.path.abspath(a.bringup))
    import config as BC
    import joints as JM
    tmp = os.path.join(HERE, "runs", f"deploy_check_cal_{os.getpid()}.json")
    os.makedirs(os.path.dirname(tmp), exist_ok=True)
    json.dump(json.load(open(a.cal)) if a.cal else synthetic_cal(BC.LEGS), open(tmp, "w"))
    BC.CAL_FILE = tmp
    import run_policy as RP
    import rlcfg as C
    from env import CyberusEnv, quat_rotate_inv
    from policy_np import Policy

    env = CyberusEnv(n_envs=1, sim_dt=C.EVAL_DT, randomize=False, nthread=1)
    J = JM.Joints(JM.load_cal())
    S = env.M.s
    q_last = [env.tg.home()]
    moved = [False]

    class SimBus:
        def move(self, targets, ms):
            pose = J.to_pose({**{i: J.count(i, 0.0) for i in BC.IDS}, **targets})
            q_last[0] = np.array([v for L in C.LEGS for v in pose[L]])
            moved[0] = True

        def unload(self, ids):
            pass

        def read(self, ids):
            q = env.sens[0, S["q"]] + env.M.offset             # joint angles now
            return {sid: round(J.count(sid, q[3 * i + j])) for i, L in enumerate(C.LEGS)
                    for j, sid in enumerate(BC.LEGS[L]) if sid in ids}

        def battery_mv(self):
            return 11800

    class SimAttitude:
        def get(self):
            g = quat_rotate_inv(env.sens[:, S["quat"]], np.array([[0.0, 0.0, -1.0]]))[0]
            return g, env.sens[0, S["gyro"]].copy(), 0.0

    logs = []
    rb = RP.PolicyRobot(SimBus(), J, SimAttitude(), Policy(a.policy), log=logs.append, logdir=None)
    states, vx_log, tilt_max, t_tick = [], [], 0.0, []
    plan = [(0.2, "stand", 0.0), (8.0, "trot", 1.0), (8.0 + a.seconds, None, 0.0), (8.2 + a.seconds, "trot", 0.0),
            (13.0 + a.seconds, "sit", 0.0)]
    vx_cmd = 0.0
    for k in range(int((17.0 + a.seconds) * BC.HZ)):
        t = k / BC.HZ
        for tt, req, v in plan:
            if abs(t - tt) < 0.5 / BC.HZ:
                if req:
                    rb.request(req)
                vx_cmd = v
        rb.set_cmd(a.vx * vx_cmd, a.wz * vx_cmd, a.vy * vx_cmd)
        moved[0] = False
        t0 = time.perf_counter()
        rb.tick()
        if rb.state == "POLICY":
            t_tick.append(time.perf_counter() - t0)
        env.step(np.zeros((1, 12)), q_override=q_last[0][None])
        if not states or states[-1] != rb.state:
            states.append(rb.state)
        g = quat_rotate_inv(env.sens[:, S["quat"]], np.array([[0.0, 0.0, -1.0]]))[0]
        tilt_max = max(tilt_max, math.degrees(math.acos(min(1.0, -g[2]))))
        if rb.state == "POLICY" and rb.pc and vx_cmd:
            vx_log.append([*env.sens[0, S["vel"]][:2], env.sens[0, S["gyro"]][2]])
    print(" -> ".join(states))
    print("\n".join("  " + m for m in logs))
    got = np.mean(vx_log[40:], 0) if len(vx_log) > 40 else np.full(3, np.nan)
    want = env.tg.limit([a.vx, a.vy, a.wz])[0]
    os.remove(tmp)
    print(f"asked vx vy wz {np.round(want, 3)}, got {np.round(got, 3)} over {len(vx_log) / BC.HZ:.1f} s, "
          f"max tilt {tilt_max:.1f} deg, policy tick {1000 * np.mean(t_tick):.2f} ms on this machine")
    ok = states[:4] == ["IDLE", "MOVING", "STAND", "POLICY"] and "MOVING" in states[4:] and states[-1] == "IDLE" \
        and tilt_max < 20 and np.all(np.abs(got - want) < [0.03, 0.03, 0.12])
    print("DEPLOY CHECK", "OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
