# Cyberus robot code

Runs on the Jetson. `run_policy.py` drives the robot and serves the control page.

| Files | Job |
|---|---|
| `run_policy.py` | Main program: policy, poses, safety stops, web page |
| `web.py` | Web server. Run alone, it has the fixed gait only and needs no IMU |
| `robot.py`, `gait.py`, `poses.py` | Stand, sit, fixed gait, poses, E-stop |
| `bus.py`, `joints.py`, `kinematics.py`, `legkin.py` | Servo protocol, calibration, leg maths |
| `icm20948.py` | IMU |
| `config.py` | Port, servo IDs and gait settings |
| `calibration.json` | Our robot's calibration. Every robot needs its own |
| `policy.npz` and files shared with `../training` | Update with `make_deploy.py` |
| `calibrate.py`, `rezero.py`, `reseat.py` | Calibrate all joints, re-zero one, or re-seat a horn |
| `scan.py`, `check_reach.py`, `check_margins.py`, `selftest.py` | Read the servos, check a calibration, offline test |

## Install
From `software` on your PC. Keep the robot's `calibration.json` and `imu_cal.json` if it has them.
```powershell
scp -r bringup cyberus@192.168.55.1:~/cyberus-bringup
```
On the Jetson:
```bash
sudo apt install -y python3-serial python3-numpy
cd ~/cyberus-bringup
python3 selftest.py      # ALL OK
python3 scan.py          # battery and 12 servo counts
```

## IMU
```bash
sudo i2cdetect -y -r 7   # the ICM-20948 shows at 68 or 69
python3 icm20948.py cal  # robot level, then rear lifted about 20 deg. Writes imu_cal.json
```
Without it, only the fixed gait works.

## Run
```bash
python3 run_policy.py          # add --dry for no hardware, also on a PC
```
Open `http://192.168.55.1:8080` over USB, or the Jetson's Wi-Fi address on port 8080. Anyone on the network can
open it: set `WEB_HOST = "192.168.55.1"` in `config.py` to allow USB only.

## First run
1. **On a stand, check the motors.** In Motors and calibration, jog each servo. Red rows read outside 0 to 1000 and
   can't move: turn those legs by hand.
2. **Calibrate.** In the same panel, choose Calibrate and follow the steps, with the robot on its belly and the feet
   clear. The pose is `docs/leg-calibration-pose.svg`. `calibrate.py` does the same from the terminal. If a joint is
   `NOT COVERED`, it says how many spline teeth to move the horn. Then run `python3 check_reach.py`.
3. **Walk in the air.** Stand up, then push the pad: each foot should sweep back on the ground line and lift going
   forward.
4. **On the floor.** Start on its belly, legs folded. Stand up, then walk at the lowest top speed.
5. 
