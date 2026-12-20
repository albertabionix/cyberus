"""Copy a trained policy and the files it shares with the robot into ../bringup.

  python make_deploy.py runs/trot/policy.npz

bringup/ keeps its own copy of the shared files so the folder can go to the Jetson by itself.
Run deploy_check.py afterwards, then copy bringup/ to the robot.
"""
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BRINGUP = os.path.join(HERE, "..", "bringup")
SHARED = ["rlcfg.py", "legkin.py", "trot.py", "policy_np.py", "geometry.json"]

if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    for f in SHARED:
        shutil.copy2(os.path.join(HERE, f), BRINGUP)
    shutil.copy2(sys.argv[1], os.path.join(BRINGUP, "policy.npz"))
    print(f"copied {', '.join(SHARED)} and {sys.argv[1]} to {os.path.abspath(BRINGUP)}")
