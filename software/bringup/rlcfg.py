"""Every setting of the RL pipeline in one place. The Jetson runner imports this file too (named rlcfg so it
 does not clash with the bring-up config.py)."""
import numpy as np

LEGS = ("FL", "FR", "RL", "RR")
LEFT = ("FL", "RL")
# servo IDs (ab/ad, arm 1, arm 2), from the bring-up config.py
SERVO_IDS = {"FL": (2, 10, 6), "FR": (1, 9, 5), "RL": (4, 8, 12), "RR": (3, 7, 11)}

# ---------------------------------------------------------------- control
CONTROL_HZ = 20                 # controller-board link: a 12-servo frame takes 44.8 ms at 9600 baud
CONTROL_DT = 1.0 / CONTROL_HZ
MOVE_MS = 50                    # move time sent with each frame; the servo ramps to the target over it
FEEDBACK = False                # True: joint positions in the observation (needs the direct 115200 bus)

# ---------------------------------------------------------------- gait generator (same as bring-up)
FREQ = 1.5                      # Hz
DUTY = 0.5
LIFT = 20.0                     # mm
STRIDE_MAX = 50.0               # mm
X0 = 10.61                      # neutral foot x in the leg frame, mm (CAD pose)
STAND_H = 100.0                 # foot tip below O1, mm
VX_RANGE = (-0.08, 0.15)        # m/s
VY_MAX = 0.08                   # m/s, sideways, + = left
WZ_MAX = 0.4                    # rad/s
LAT_MAX = 40.0                  # mm, largest sideways stride of one foot
TRACK = None                    # mm between left and right feet; None = from geometry.json

# ---------------------------------------------------------------- policy action
# residual joint angles added to the generator, rad: (ab/ad, arm 1, arm 2) per leg
ACTION_SCALE = np.tile([0.15, 0.15, 0.15], 4)
ABAD_LIM = np.radians((-20.0, 20.0))
PITCH_LIM = np.radians((175.0, 380.0))

# ---------------------------------------------------------------- servo model (HiWonder bus servos)
# A voltage-driven DC motor behind a position loop: tau = clip(kp*(q_set - q) - kv*qdot, +-tau_stall)
# minus a back-EMF term b*qdot with b = tau_stall / omega_noload (MuJoCo joint damping).
SERVO = {
    "HX-35HM": dict(tau_stall=3.43, omega0=5.51),   # pitch joints
    "HTD-45H": dict(tau_stall=4.41, omega0=5.51),   # ab/ad joints. No-load speed not on file: same as HX-35HM
}
KP = 40.0                       # N m/rad, nominal position-loop stiffness (bench ID replaces this)
KV = 0.05                       # N m s/rad
ARMATURE = 0.003                # kg m^2, reflected rotor inertia
FRICTIONLOSS = 0.02             # N m

# ---------------------------------------------------------------- simulation
SIM_DT = 0.005                  # physics step for training (10 per control step)
EVAL_DT = 0.001                 # physics step for the sim-to-sim check
EPISODE_S = 20.0
CMD_RESAMPLE_S = 5.0
FOOT_RADIUS = 0.020

# ---------------------------------------------------------------- domain randomization (training)
NOMINAL_FRICTION = 0.4           # PLA feet (pin-on-disc tests of printed PLA: about 0.38 to 0.57)
RAND = dict(
    friction=(0.25, 0.7),
    torso_mass_scale=(0.85, 1.15),
    torso_com_mm=10.0,
    leg_mass_scale=(0.9, 1.1),
    kp_scale=(0.5, 1.6),
    tau_scale=(0.8, 1.1),
    omega0=(4.5, 6.5),
    armature=(0.001, 0.006),
    frictionloss=(0.0, 0.05),
    delay_s=(0.040, 0.090),          # frame transmit + controller forwarding, before the servo starts its ramp
    cal_offset_deg=1.5,              # per-joint calibration error
    imu_tilt_deg=2.0,                # IMU mounting error
    gyro_bias=0.02,
    push_interval_s=4.0,
    push_mps=0.20,
)
OBS_NOISE = dict(gravity=0.02, gyro=0.05, qpos=0.01)

# ---------------------------------------------------------------- reward
REWARD = dict(
    vx=1.0, vx_sigma2=0.002,         # each control step, vx and vy together
    wz=0.6, wz_sigma2=0.04,
    mean_v=1.0, mean_v_sigma2=0.0004,    # the same, averaged over about one gait cycle
    mean_wz=1.0, mean_wz_sigma2=0.006,
    mean_alpha=0.12,
    vz=-2.0, rp_rate=-0.05, tilt=-3.0,
    action_rate=-0.01, action=-0.005,
    torque=-0.002, overspeed=-0.05, overspeed_at=4.5,
    fall=-10.0,
)
FALL_TILT = np.sin(np.radians(40.0))
FALL_HEIGHT = 0.07               # m, torso CoM

# ---------------------------------------------------------------- PPO
PPO = dict(
    n_envs=128, n_steps=48, epochs=5, minibatches=4,
    gamma=0.99, lam=0.95, clip=0.2, lr=3e-4, kl_target=0.01,
    entropy=0.003, value_coef=1.0, max_grad_norm=1.0, init_std=0.5,
    actor=(128, 128), critic=(256, 256), mirror=1.0,
)
