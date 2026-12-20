# Cyberus ROS 2 stack

`cyberus_ros` runs the learned trot policy under ROS 2. It imports the robot code from a folder
(`code_dir`, the `software/bringup` folder), so calibration, limits and E-stops are the same.
Tested on Humble with mock servos and a mock IMU (`test/dry_run.py`). Not yet run on the robot.

| Node | Job |
|---|---|
| `cyberus_controller` | Owns the servo bus and IMU, runs the policy at 20 Hz |
| `cyberus_web_teleop` | The control page on port 8080, sent through ROS. No motor jog or calibration: use `run_policy.py` |

| Interface | Type | Notes |
|---|---|---|
| `/cmd_vel` (in) | `geometry_msgs/Twist` | Also the heartbeat: silent for 0.5 s stops the trot. `linear.y` walks sideways |
| `/cyberus/stand`, `trot`, `sit`, `estop` | `std_srvs/Trigger` | `trot` toggles |
| `/cyberus/use_policy` | `std_srvs/SetBool` | true = policy, false = open-loop gait |
| `/cyberus/pose` (in) | `std_msgs/String` | A name from `poses.py`, for example `Bow` |
| `/joint_commands` (out) | `sensor_msgs/JointState` | Commanded angles, not measured |
| `/imu/data` (out) | `sensor_msgs/Imu` | Roll, pitch and rates. Yaw is always 0 |
| `/battery_state`, `/cyberus/status` (out) | `BatteryState`, JSON in a `String` | |

## Install on the Jetson
Put the robot code in `~/cyberus-bringup` first (see `software/bringup/README.md`), and copy this folder to `~/ros2_ws`.
```bash
ls /opt/ros                                # humble on Ubuntu 22.04, jazzy on 24.04
cd ~/ros2_ws && source /opt/ros/*/setup.bash
colcon build && source install/setup.bash
```

## Run
Add `code_dir:=<folder>` if the robot code is not in `~/cyberus-bringup`.
```bash
ros2 launch cyberus_ros cyberus.launch.py dry:=true     # no motors
sudo systemctl stop cyberus-web                         # only if the page runs as a service: it holds the servo port
ros2 launch cyberus_ros cyberus.launch.py               # real motors
```
Then use the page on port 8080. Ctrl-C cuts torque, so press Sit down first.
The launch file keeps ROS on this computer only. Run `export ROS_LOCALHOST_ONLY=1` before using `ros2`
commands in another terminal.
