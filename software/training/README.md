# Cyberus RL training

Fusion CAD to MuJoCo model to a trained walking policy, on the hardware control path the robot uses
(controller board, 9600 baud, 20 Hz, write-only).

## Layout

| Stage | Files | Output |
|---|---|---|
| 1. CAD export | `fusion_export.py` (runs inside Fusion) | `fusion_export.json` |
| 2. Geometry | `geometry.py` | `geometry.json` (rigid groups, mass, linkage points) |
| 3. Model | `build_model.py`, `model.py` | `cyberus.xml`, `model_meta.json`, stand check |
| 4. Training | `rlcfg.py`, `legkin.py`, `trot.py`, `env.py`, `train.py` | `runs/<name>/policy.npz`, `log.csv`, `ckpt.pt` |
| 5. Checks | `evaluate.py`, `deploy_check.py` | tables, optional video |
| 6. Jetson | `make_deploy.py` | updates `../bringup` |

All settings live in `rlcfg.py`. The Jetson runs the same `rlcfg.py`, `legkin.py`, `trot.py` and `policy_np.py`, so the
generator, kinematics and network are the same code in simulation and on the robot.

## Python environment (Windows)

Made with Python 3.14.

```powershell
cd software\training
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 1 to 3. Geometry and model

The outputs are in the repo, so skip this unless the CAD changes. Fusion is the source of truth. After a CAD change, run
`fusion_export.py` in Fusion with PETG Cyberus active, then:

```powershell
python geometry.py
python build_model.py
python model.py
```

- `geometry.py` groups every body into torso, ab/ad, arm 1, arm 2, coupler and foot for each leg. Fasteners and bearings go to the nearest part. It finds O1, O2, P1, P2, P0 and T from the hole axes of the arm plates, coupler and foot plate.
- Printed parts are scaled from solid to printed mass (chassis prints 0.85, TPU foot 0.61, the rest in `PRINT_RATIO`). The Jetson placeholder is scaled to its 174 g spec, and 80 g of wiring is added to the torso.
- `legkin.py` uses the same leg frame as the robot's `kinematics.py` (origin O1, +x rearward, +y up).
- `model.py` stands the robot for 3 s and prints foot forces, servo torques and the five-bar closure error.

## 4. Training

```powershell
python train.py                              # 3 M control steps
python train.py --steps 5e6 --name long      # as long as the shipped policy
python train.py --name trot --resume
```

- The policy outputs 12 joint residuals (0.15 rad full scale) on top of the trot generator (1.5 Hz, 20 mm lift, 50 mm stride cap, vx -0.08 to 0.15 m/s, vy +-0.08 m/s, wz +-0.4 rad/s).
- The actor sees 23 numbers, all measurable on the robot: IMU gravity direction and gyro, the command, the gait phase and the previous action. `--feedback` adds the 12 joint angles. That needs the direct 115200-baud bus, so `run_policy.py` refuses such a policy.
- Each command reaches the servo after a random 40 to 90 ms delay. The servo then ramps to it over the 50 ms move time, as the Hiwonder move command does.
- The servo model is a position loop clamped at stall torque, with back-EMF damping of stall torque divided by no-load speed. This caps joint speed near 5.5 rad/s, as on the HX-35HM.
- Randomized per episode: friction, torso and leg mass, CoM, servo stiffness, torque, speed, armature and friction, delay, per-joint calibration error, IMU tilt and gyro bias, and pushes.
- Training runs on the CPU with `mujoco.rollout`. The shipped policy took about 15 minutes for 5 M steps.
- `runs/omni-s1` holds the checkpoint and log of the shipped policy. Other runs are ignored by Git.

## 5 and 6. Checks and deployment

```powershell
python evaluate.py runs\trot\policy.npz
python evaluate.py runs\trot\policy.npz --video walk.mp4
python make_deploy.py runs\trot\policy.npz
python deploy_check.py
python deploy_check.py --cal ..\bringup\calibration.json
```

- `evaluate.py` runs at 1 ms physics (training used 5 ms), nominal and randomized. It compares the policy against the generator alone.
- `deploy_check.py` runs the robot's own `run_policy.py` against the simulator. Web commands go through the state machine, calibration counts and a simulated bus. It covers stand, walk, stop and sit. `--vx`, `--vy` and `--wz` set the command.
- Then copy `bringup/` to the Jetson: see `../bringup/README.md`.

## Values to replace with measurements

| Item | Now | Where |
|---|---|---|
| Servo stiffness, delay | kp 40 N m/rad, delay 40 to 90 ms (guesses) | `rlcfg.py` KP, RAND delay_s |
| HTD-45H no-load speed | assumed equal to HX-35HM, 5.51 rad/s | `rlcfg.py` SERVO |
| Robot mass | 2.975 kg from CAD with infill corrections | weigh it |
| Foot friction | 0.25 to 0.7 randomized (feet are PLA, CAD has TPU) | `rlcfg.py` RAND friction |
| IMU bus and address | i2c-7, 0x68 or 0x69 | `../bringup/icm20948.py` |
