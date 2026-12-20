<p align="center">
  <img src="media/banner-animated.gif" alt="Cyberus, The Robot Dog" width="100%">
</p>

# Cyberus

Cyberus is a 12-DOF quadruped robot dog built by members of [Alberta Bionix](https://www.albertabionix.ca/), a student design team at the University of Alberta. It is intended to be a platform for learning about mechanical prototyping, computer vision, and reinforcement learning.

## Specifications

| Item | Value |
|---|---|
| Mass | 2.8 kg |
| Footprint | 194 mm stance length, 233 mm stance width |
| Actuators | 12 Hiwonder bus servos (4 × HTD-45H, 8 × HX-35HM) |
| Electronics | NVIDIA Jetson Orin Nano, stereo camera, IMU, 3S LiPo |
| Cost | $1,400 CAD |

Each leg has three degrees of freedom, with one motor enabling hip swing, and two motors driving a five-bar linkage that moves the foot forward, back, up and down.

## Repository layout

<!-- TODO: edit to match the repo. -->

| Folder | Contents |
|---|---|
| `cad/` | STEP and STL files |
| `docs/` | Assembly manual and documentation |
| `software/` | [Policy training, robot code, web control page and ROS 2 nodes](software/README.md) |
| `media/` | Images and videos |

## Credits

- The first version of Cyberus (V1) was designed and developed as a MEC E 460 capstone project by Alan Sheen, Bryant Casem, Fardeen Madhurjo, Francis Tran, Bobby Zhao, and Amy Jeong.
- Additional work on the first version of Cyberus (V1.5) was done by Alan Sheen, Byrant Casem, Dylan Sheen, Ayman Sheikh, and Andrew Chan, and Simon Wong. 
- The second version of Cyberus (V2) was designed and built as a MEC E 409 project by Simon Wong.

## License

Cyberus is released under the [MIT License](LICENSE).
