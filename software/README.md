# Cyberus software

| Folder | Contents | Runs on |
|---|---|---|
| `training/` | MuJoCo model built from the CAD, policy training and checks | PC |
| `bringup/` | Robot code and web control page | Jetson |
| `ros2_ws/` | Optional ROS 2 nodes around `bringup/` | Jetson |

`bringup/` ships with a trained policy, so training is only needed to change the gait.

1. Train: see `training/README.md`.
2. `python make_deploy.py runs/<name>/policy.npz`, then `python deploy_check.py`.
3. Copy `bringup/` to the Jetson, calibrate and run: see `bringup/README.md`.
