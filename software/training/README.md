# Cyberus training

Builds a MuJoCo model of Cyberus from the CAD and trains a walking policy for it.

The policy adds small joint corrections to a fixed trot (`trot.py`), using only what the robot can measure: IMU gravity
and gyro, the command, the gait phase and its last output. The servo link is simulated as it is on the robot: 20 Hz,
write-only, 40 to 90 ms delay. Mass, friction, servo strength and delay, calibration and IMU errors are randomized.

All settings are in `rlcfg.py`. `rlcfg.py`, `legkin.py`, `trot.py` and `policy_np.py` are also used on the robot:
edit them here and copy them over with `make_deploy.py`.

## Setup
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## After a CAD change
The outputs are committed, so skip this otherwise. Run `fusion_export.py` in Fusion with PETG Cyberus open, then:
```powershell
python geometry.py      # groups the bodies into links and finds the joint positions
python build_model.py   # writes cyberus.xml
python model.py         # stands the model for 3 s and prints foot forces and servo torques
```

## Train and check
```powershell
python train.py --steps 5e6 --name trot     # about 15 min on the CPU. --resume continues a run
python evaluate.py runs\trot\policy.npz     # tracking and falls, nominal and randomized. --video walk.mp4
python make_deploy.py runs\trot\policy.npz  # copies the policy and shared files to ../bringup
python deploy_check.py                      # runs the robot's own code against the simulator
```
`runs/omni-s1` is the shipped policy. Other runs aren't committed.

A policy trained with `--feedback` also sees the joint angles. The robot can't read them at 20 Hz, so `run_policy.py`
refuses it.

## Not measured yet
| Value | Now | Where |
|---|---|---|
| Servo stiffness and delay | kp 40 N m/rad, 40 to 90 ms | `KP`, `RAND` in `rlcfg.py` |
| HTD-45H top speed | same as HX-35HM, 5.51 rad/s | `SERVO` in `rlcfg.py` |
| Mass | 2.975 kg, from CAD | weigh the robot |
| Foot friction | 0.25 to 0.7 (feet are PLA) | `RAND` in `rlcfg.py` |
