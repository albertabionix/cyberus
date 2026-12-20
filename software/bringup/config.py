"""All settings in one place."""
import os

# Serial link to the Hiwonder Bus Servo Controller (9600 baud).
# Header UART, Jetson pins 8/10. The controller micro-USB would be /dev/ttyUSB0 or /dev/ttyACM0.
PORT = "/dev/ttyTHS1"
BAUD = 9600

# Servo IDs per leg: (ab/ad, arm 1 = front pitch servo, arm 2 = rear pitch servo)
LEGS = {
    "FL": (2, 10, 6),
    "FR": (1, 9, 5),
    "RL": (4, 8, 12),
    "RR": (3, 7, 11),
}
IDS = [i for ids in LEGS.values() for i in ids]

# The servos report a full turn as 1500 counts (0.24 deg per count, 360 deg). Only 0..1000 can be
# commanded. HX-35HM reads 0..1500, HTD-45H about -250..1250. Readings jump by 1500 at the wrap.
COUNTS_PER_TURN = 1500

CAL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibration.json")

# Control loop. 12-servo move frame = 43 bytes = 44.8 ms at 9600 baud.
HZ = 20

# Stance, in the leg frame (origin front pitch axis, +x rearward, +y up), mm
X0 = 10.61          # neutral foot x (CAD pose)
STAND_H = 100.0     # foot below the front pitch axis when standing (CAD pose)
LIE_H = 72.0        # folded pose. 65 mm or less breaks the linkage rules
FOLD_S = 1.5
RISE_S = 2.5
SIT_S = 2.0

# Trot. Stride from the MEC E 409 linkage optimisation: 50 mm, duty 0.5, design trot 2 Hz / 0.2 m/s.
# At 2 Hz the pitch servos are commanded 5.3 rad/s, 96 % of the HX-35HM no-load 5.51, so under load
# they lag and the stride shrinks. 1.5 Hz keeps the full 50 mm stride at 4.0 rad/s (72 %).
FREQ = 1.5          # Hz. Set 2.0 for the full design trot
LIFT = 20.0         # mm. 30 mm breaks the 22 mm shaft-clearance rule at 50 mm stride
STRIDE_MAX = 50.0   # mm, design stride
SWING_RAMP = 0.2    # swing x profile: trapezoidal velocity, 20 % ramps (peak 1.25 x mean, cosine is 1.57 x)
VX_MAX = STRIDE_MAX * FREQ / 0.5 / 1000   # m/s at the full 50 mm stride (0.15 at 1.5 Hz)
VX_MIN = -0.08      # m/s
WZ_MAX = 0.4        # rad/s
TRACK = 200.0       # mm between left and right feet (estimate, measure it)
ACC_V = 0.4         # m/s^2
ACC_W = 1.5         # rad/s^2

# Limits and safety
# The optimiser's 175 to 380 deg arm range and 22 mm shaft clearance are design margins, not
# physical stops: they apply to the gait (strict IK). Commands are bounded by the servo windows.
PITCH_LIM = (90.0, 470.0)    # deg, wide on purpose: never clamps a real pose
ABAD_LIM = (-35.0, 35.0)     # deg
WATCHDOG_S = 0.5             # no command from the web page for this long: stop trotting

WEB_HOST = "0.0.0.0"
WEB_PORT = 8080
