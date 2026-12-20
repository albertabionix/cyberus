# Cyberus ROS 2

Runs the robot code from `software/bringup` under ROS 2, with the same calibration, limits and E-stops.
Tested on Humble with simulated motors only (`test/dry_run.py`).

| Node | Job |
|---|---|
| `cyberus_controller` | Owns the servos and IMU, runs the policy at 20 Hz |
| `cyberus_web_teleop` | The control page on port 8080, through ROS. No motor tools: use `run_policy.py` for those |

| Interface | Type | Notes |
|---|---|---|
| `/cmd_vel` | `Twist` in | Also the heartbeat: 0.5 s without it stops walking. `linear.y` is sideways |
| `/cyberus/stand`, `trot`, `sit`, `estop` | `Trigger` | `trot` steps in place until called again |
| `/cyberus/use_policy` | `SetBool` | true: policy, false: fixed gait |
| `/cyberus/pose` | `String` in | A pose name from `poses.py`, e.g. `Bow` |
| `/joint_commands` | `JointState` out | Commanded, not measured |
| `/imu/data` | `Imu` out | Yaw is always 0 |
| `/battery_state`, `/cyberus/status` | out | Status is JSON in a `String` |

## Install
With the robot code in `~/cyberus-bringup`, copy this folder to `~/ros2_ws`, then:
```bash
cd ~/ros2_ws && source /opt/ros/*/setup.bash
colcon build && source install/setup.bash
```

## Run
```bash
ros2 launch cyberus_ros cyberus.launch.py dry:=true   # simulated motors
ros2 launch cyberus_ros cyberus.launch.py             # real motors. Stop run_policy.py first: it holds the port
```
Add `code_dir:=<folder>` if the code isn't in `~/cyberus-bringup`. ROS stays on this computer: run
`export ROS_LOCALHOST_ONLY=1` before `ros2` commands in another terminal. Ctrl-C cuts torque, so sit down first.
