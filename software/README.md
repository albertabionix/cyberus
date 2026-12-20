# Cyberus software

| Folder | Contents | Runs on |
|---|---|---|
| `training/` | CAD export to MuJoCo model, PPO training and simulator checks | PC |
| `bringup/` | Robot code: servo bus, IMU, calibration, policy runner and web control page | Jetson |
| `ros2_ws/` | Optional ROS 2 nodes around `bringup/` | Jetson |

## From training to walking

1. Train a policy: `training/README.md`.
2. Copy it into `bringup/` with `python make_deploy.py runs/<name>/policy.npz`, then run `python deploy_check.py`.
3. Copy `bringup/` to the Jetson and calibrate: `bringup/README.md`.
4. Run `python3 run_policy.py` on the Jetson and open the web page.

`bringup/` already holds a trained policy, from `training/runs/omni-s1`, so steps 1 and 2 are only needed to change the gait.
