# Cyberus robot code

Stand, walk with the learned policy, hold poses, calibrate and move single motors from a web page served by the Jetson.
Needs `python3-serial` and `python3-numpy`.

| File | Job |
|---|---|
| `config.py` | Port, servo IDs, stance, gait and safety settings |
| `bus.py` | Hiwonder Bus Servo Controller protocol (9600 baud) |
| `kinematics.py` | Five-bar FK/IK and linkage validity rules |
| `joints.py` | Servo counts to joint angles through `calibration.json` |
| `gait.py` | Open-loop diagonal trot |
| `robot.py` | Stand up, stand, trot, sit, E-stop |
| `manual.py` | Individual servo jog and torque on/off (only while idle) |
| `run_policy.py` | Runs the learned policy, the poses and the web page. Run this |
| `web.py` | The web server. Run by itself, it gives the open-loop trot only and needs no IMU |
| `policy.npz`, `policy_np.py` | The trained policy and its numpy forward pass |
| `rlcfg.py`, `trot.py`, `legkin.py`, `geometry.json` | Shared with `../training`. Update them with `make_deploy.py` |
| `icm20948.py` | IMU reader, attitude filter and IMU calibration |
| `poses.py` | The static poses |
| `calibration.json` | Joint calibration of our robot. Every robot needs its own |
| `static/index.html` | Control page |
| `calibrate.py` | One-time joint calibration in the pose of `docs/leg-calibration-pose.svg` |
| `calib_web.py` | The same calibration, run from the page (Motors and calibration, then Calibrate) |
| `reseat.py` | Re-seat a horn with the servo held at its centring count, then re-zero |
| `rezero.py` | Re-zero single joints after moving a horn (one pose, no pushes) |
| `check_margins.py` | Checks every servo has room for the stand-up, trot and turns (reads calibration only) |
| `check_reach.py` | Checks the calibration covers walking in every direction and all poses |
| `report.py` | Calibration analysis used by the tools above |
| `scan.py` | Battery and servo counts. `python3 scan.py off` turns torque off |
| `selftest.py` | Offline test |

## Install on the Jetson
From the `software` folder on your PC. If the robot already has this folder, keep its `calibration.json` and `imu_cal.json`.
```powershell
scp -r bringup cyberus@192.168.55.1:~/cyberus-bringup
ssh cyberus@192.168.55.1
```
On the Jetson:
```bash
sudo apt install -y python3-serial python3-numpy
cd ~/cyberus-bringup
python3 selftest.py               # ends with ALL OK
python3 scan.py                   # battery and 12 counts. ! = outside 0..1000
python3 check_reach.py            # ends with ALL REACHABLE. Run it after every calibration
```

## Set up the IMU
```bash
sudo i2cdetect -y -r 7            # ICM-20948 shows at 68 or 69
python3 icm20948.py               # raw readings, |a| close to 1.00 at rest
python3 icm20948.py cal           # level, then rear lifted about 20 deg. Writes imu_cal.json
python3 icm20948.py att           # nose down: gravity x goes positive
```
Without the IMU, `run_policy.py` starts with the open-loop gait only.

## Run the web page
```bash
python3 run_policy.py --dry       # no motors, no IMU. Also works on a PC
python3 run_policy.py             # the real robot
```
Open `http://192.168.55.1:8080` in a browser on your PC (USB link), or `http://<Jetson Wi-Fi IP>:8080` on your phone.

Anyone on the same network can open this page. Set `WEB_HOST = "192.168.55.1"` in `config.py` to allow only the USB link.

## Order of work
1. **Motors panel, robot on a stand.** It works before calibration.
   - Open "Motors and calibration" to see every servo's live count.
   - Red rows sit outside 0..1000. They can't be commanded, so move those legs by hand until they read inside.
   - Use the jog buttons to confirm each ID moves the joint you expect.
2. **Calibrate.** From the page: open "Motors and calibration", choose Calibrate, tick the legs, press Start calibration and follow the steps (Capture pose, then Ready and Capture for each push). Or from the terminal, as below. See `docs/leg-calibration-pose.svg`. Stop `run_policy.py` with Ctrl-C, rest the robot on its belly on a flat table with the feet clear, and run `python3 calibrate.py`.
   - Torque goes off. Put every leg in the calibration pose: arm 2 straight down, the coupler vertical, the leg plane vertical. Use a level or a square for the two vertical links. Press Enter once for all legs.
   - Then, for each leg, push the foot up, then forward, then outward, about 2 cm each, pressing Enter at each. These pushes give each servo's direction.
   - If it prints `NOT COVERED`, it says how many spline teeth to move that horn and which way. Then redo that leg, for example `python3 calibrate.py RR`.
3. **Stand and trot in the air**, still on the stand.
   - Run `python3 run_policy.py`, press Stand up, then push the pad up.
   - Each foot should sweep rearward on the ground line and lift on the way forward.
4. **On the floor.** Start with the robot on its belly and the legs folded under it. Stand, then walk with the top speed at its lowest.

## Safety behaviour
- **Walking with the policy refuses to start** if IMU data is stale or the robot is not level. It E-stops on a tilt above 35 deg or IMU data older than 0.1 s.
- **Stand refuses** if a servo doesn't answer, a servo reads outside 0..1000, an arm is outside its limits, or a five-bar can't close.
- **Stand starts gently.** It engages each servo where it already is, folds the feet, then rises over 2.5 s.
- **The page sends a heartbeat at 10 Hz.** If it stops for 0.5 s (page closed, hidden or disconnected), the trot stops and the robot stands.
- **E-STOP** (button or space bar) turns all torque off. So does "Release all motors". Expect the robot to drop onto its belly.
- **Motor panel moves only work while idle.** They are relative to a fresh read, capped at 60 deg/s, and never touch a servo outside 0..1000. After calibration, they also respect the joint limits and five-bar closure.
- **Ctrl-C turns torque off immediately.** Press Sit down first if the robot is standing.

## Limits
- The battery voltage is only shown, with a warning under 10.5 V. Nothing stops the robot when it is low.
- 20 Hz open-loop position commands. That is the controller's 9600-baud ceiling.
- Trot: the optimised 50 mm stride at 1.5 Hz, 0.15 m/s, trapezoidal swing, 20 mm lift. Peak pitch joint speed is 4.0 rad/s against the HX-35HM's 5.51 rad/s no-load speed. The full design trot (2 Hz, 0.2 m/s) is `FREQ = 2.0` in `config.py`, at 96 % of the no-load speed.
- Drag the pad or hold W to walk. The robot stands again about a second after you let go.
- A horn that slips one tooth still gives a five-bar that closes, so the startup check can't catch it. Recalibrate a leg after any crash.
