import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Slider
from matplotlib.patches import Rectangle

# =========================
# Physical parameters (LPH-040-like)
# =========================
L1 = 0.200  # 200 mm
L2 = 0.200  # 200 mm

WORKSPACE_WIDTH = 1.2
HALF_W = WORKSPACE_WIDTH / 2.0

BASE_LEFT = np.array([-0.3, 0.0])
BASE_RIGHT = np.array([+0.3, 0.0])

SAFE_DISTANCE_INIT = 0.12  # [m] initial collision threshold (5 cm)
safe_distance_current = SAFE_DISTANCE_INIT

NUM_SAMPLES_PER_LINK = 7
CYCLE_STEPS = 500  # steps per full cycle (home -> tray -> box -> home)
SEGMENT_COUNT = 3
SEGMENT_STEPS = CYCLE_STEPS // SEGMENT_COUNT
SEGMENT_DT = 1.0 / SEGMENT_STEPS

# =========================
# Kinematics
# =========================
def forward_kinematics(theta1, theta2, base):
    x0, y0 = base
    x1 = x0 + L1 * np.cos(theta1)
    y1 = y0 + L1 * np.sin(theta1)
    x2 = x1 + L2 * np.cos(theta1 + theta2)
    y2 = y1 + L2 * np.sin(theta1 + theta2)
    return np.array([x0, y0]), np.array([x1, y1]), np.array([x2, y2])


def inverse_kinematics(x, y, base, elbow="up"):
    bx, by = base
    dx = x - bx
    dy = y - by
    d2 = dx * dx + dy * dy
    d = np.sqrt(d2)

    d = np.clip(d, 1e-9, L1 + L2 - 1e-9)

    cos_theta2 = (d2 - L1**2 - L2**2) / (2.0 * L1 * L2)
    cos_theta2 = np.clip(cos_theta2, -1.0, 1.0)
    sin_sq = max(0.0, 1.0 - cos_theta2**2)
    if elbow == "up":
        sin_theta2 = np.sqrt(sin_sq)
    else:
        sin_theta2 = -np.sqrt(sin_sq)
    theta2 = np.arctan2(sin_theta2, cos_theta2)

    k1 = L1 + L2 * cos_theta2
    k2 = L2 * sin_theta2
    theta1 = np.arctan2(dy, dx) - np.arctan2(k2, k1)
    return theta1, theta2

# =========================
# Interpolation helpers
# =========================
def smooth01(s):
    s = np.clip(s, 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * s)

def interpolate_segment(s, theta_start, theta_end):
    u = smooth01(s)
    theta1 = theta_start[0] + (theta_end[0] - theta_start[0]) * u
    theta2 = theta_start[1] + (theta_end[1] - theta_start[1]) * u
    return theta1, theta2

# =========================
# Collision detection
# =========================
def sample_link_points(p_start, p_end, num=NUM_SAMPLES_PER_LINK):
    t = np.linspace(0.0, 1.0, num)[:, None]
    p_start = np.asarray(p_start)
    p_end = np.asarray(p_end)
    return p_start + t * (p_end - p_start)

def sample_arm_points(p0, p1, p2):
    pts1 = sample_link_points(p0, p1)
    pts2 = sample_link_points(p1, p2)
    return np.vstack([pts1, pts2])

def arms_too_close(points_left, points_right, safe_distance):
    p0L, p1L, p2L = points_left
    p0R, p1R, p2R = points_right

    ptsL = sample_arm_points(p0L, p1L, p2L)
    ptsR = sample_arm_points(p0R, p1R, p2R)

    diff = ptsL[:, None, :] - ptsR[None, :, :]
    d2 = np.sum(diff * diff, axis=2)
    min_dist = np.sqrt(np.min(d2))

    return (min_dist < safe_distance), min_dist

# =========================
# Tray
# =========================
tray_width = 0.459
tray_height = 0.334
tray_center = np.array([0.0, 0.25])
tray_origin = (tray_center[0] - tray_width / 2.0,
               tray_center[1] - tray_height / 2.0)

# home positions (initial)
LEFT_HOME_POS = BASE_LEFT + np.array([0.0, 0.10])
RIGHT_HOME_POS = BASE_RIGHT + np.array([0.0, 0.10])

# Random tray point for left/right arm
def random_tray_point(side):
    # Full tray bounds
    x_min = tray_center[0] - tray_width / 2.0
    x_max = tray_center[0] + tray_width / 2.0
    y_min = tray_center[1] - tray_height / 2.0
    y_max = tray_center[1] + tray_height / 2.0

    # Split tray into left/right halves to reduce overlap
    if side == "left":
        x_max = tray_center[0]
    else:
        x_min = tray_center[0]

    x = np.random.uniform(x_min, x_max)
    y = np.random.uniform(y_min, y_max)
    return np.array([x, y])

# =========================
# Vertical boxes below the robots
# =========================
# Box size: 200 x 80 mm, vertical along y-axis -> height 0.200 (y), width 0.080 (x)
box_width = 0.080
box_height = 0.200

total_boxes_width = 4 * box_width
boxes_row_center_x = 0.0
boxes_row_y = -0.25  # below the bases (bases at y=0)

x_leftmost = boxes_row_center_x - total_boxes_width / 2.0

box_centers = []
for i in range(4):
    cx = x_leftmost + (i + 0.5) * box_width
    cy = boxes_row_y
    box_centers.append(np.array([cx, cy]))

left_box_centers = box_centers[0:2]
right_box_centers = box_centers[2:4]

def random_point_in_box(center):
    cx, cy = center
    x = cx + (np.random.rand() - 0.5) * box_width
    y = cy + (np.random.rand() - 0.5) * box_height
    return np.array([x, y])

def random_box_target(side):
    if side == "left":
        c = left_box_centers[np.random.randint(len(left_box_centers))]
    else:
        c = right_box_centers[np.random.randint(len(right_box_centers))]
    return random_point_in_box(c)

# Precompute fixed home IK
LEFT_THETA_HOME = inverse_kinematics(LEFT_HOME_POS[0], LEFT_HOME_POS[1], BASE_LEFT)
RIGHT_THETA_HOME = inverse_kinematics(RIGHT_HOME_POS[0], RIGHT_HOME_POS[1], BASE_RIGHT)

# =========================
# Arm state machine: home -> tray -> box -> home
# =========================
class ArmState:
    """
    segment:
      0: home -> tray
      1: tray -> box
      2: box  -> home

    s in [0,1) progress inside segment.
    Home and tray targets re-generated as needed to ensure:
      home -> (random tray point) -> (random box) -> home -> ...
    """

    def __init__(self, side, base, theta_home):
        self.side = side
        self.base = base
        self.theta_home = theta_home

        # initial tray and box targets
        tray_target = random_tray_point(side)
        box_target = random_box_target(side)
        self.theta_tray = inverse_kinematics(tray_target[0], tray_target[1], base)
        self.theta_box = inverse_kinematics(box_target[0], box_target[1], base)

        self.segment = 0  # start from home -> tray
        self.s = 0.0

    def _segment_start_end(self):
        if self.segment == 0:
            return self.theta_home, self.theta_tray
        elif self.segment == 1:
            return self.theta_tray, self.theta_box
        else:
            return self.theta_box, self.theta_home

    def pose_from_current_state(self):
        theta_start, theta_end = self._segment_start_end()
        theta1, theta2 = interpolate_segment(self.s, theta_start, theta_end)
        return forward_kinematics(theta1, theta2, self.base)

    def step_simulate(self):
        """
        Simulate one time step, returning:
          new_state (copy), (p0,p1,p2)
        """
        new = ArmState(self.side, self.base, self.theta_home)
        # copy relevant fields
        new.theta_tray = self.theta_tray
        new.theta_box = self.theta_box
        new.segment = self.segment
        new.s = self.s

        new.s += SEGMENT_DT
        if new.s >= 1.0:
            new.s -= 1.0
            if new.segment == 0:
                # just finished home->tray, next is tray->box
                new.segment = 1
            elif new.segment == 1:
                # just finished tray->box, next is box->home
                new.segment = 2
            else:
                # finished box->home, next cycle: regenerate tray & box
                new.segment = 0
                tray_target = random_tray_point(self.side)
                box_target = random_box_target(self.side)
                new.theta_tray = inverse_kinematics(tray_target[0], tray_target[1], self.base)
                new.theta_box = inverse_kinematics(box_target[0], box_target[1], self.base)

        p0, p1, p2 = new.pose_from_current_state()
        return new, (p0, p1, p2)

# =========================
# Matplotlib setup
# =========================
fig, ax = plt.subplots()
plt.subplots_adjust(bottom=0.25)

ax.set_aspect("equal", "box")
ax.set_xlim(-HALF_W - 0.05, HALF_W + 0.05)
ax.set_ylim(-0.5, 0.7)

ax.set_xlabel("X [m]")
ax.set_ylabel("Y [m]")
ax.set_title("Dual SCARA: Tray → Vertical Boxes (Home→Tray→Box→Home)")

ax.axvline(-HALF_W, linestyle="--", linewidth=1, alpha=0.4)
ax.axvline(+HALF_W, linestyle="--", linewidth=1, alpha=0.4)

# Bases
ax.scatter([BASE_LEFT[0], BASE_RIGHT[0]],
           [BASE_LEFT[1], BASE_RIGHT[1]],
           marker="s", zorder=5, label="Bases")

# Tray
tray_patch = Rectangle(tray_origin, tray_width, tray_height,
                       fill=False, linestyle=":", linewidth=1.5, alpha=0.7)
ax.add_patch(tray_patch)
ax.text(tray_center[0], tray_center[1], "Tray",
        ha="center", va="center", fontsize=9)

# 4 vertical boxes below, side-by-side
for i, c in enumerate(box_centers):
    origin = (c[0] - box_width / 2.0, c[1] - box_height / 2.0)
    patch = Rectangle(origin, box_width, box_height,
                      fill=False, linestyle="-.", linewidth=1.5, alpha=0.8)
    ax.add_patch(patch)
    ax.text(c[0], c[1], f"B{i+1}", ha="center", va="center", fontsize=7)

# Home markers
ax.scatter([LEFT_HOME_POS[0], RIGHT_HOME_POS[0]],
           [LEFT_HOME_POS[1], RIGHT_HOME_POS[1]],
           marker="x", zorder=5, label="Home")

(left_line,) = ax.plot([], [], "-o", lw=3, label="Left arm")
(right_line,) = ax.plot([], [], "-o", lw=3, label="Right arm")
(left_path_line,) = ax.plot([], [], "--", alpha=0.3)
(right_path_line,) = ax.plot([], [], "--", alpha=0.3)

ax.legend(loc="upper right")

collision_text = ax.text(0.02, 0.98, "",
                         transform=ax.transAxes,
                         ha="left", va="top", fontsize=9)

# =========================
# Animation state
# =========================
left_arm = ArmState("left", BASE_LEFT, LEFT_THETA_HOME)
right_arm = ArmState("right", BASE_RIGHT, RIGHT_THETA_HOME)

# To create some left/right staggering, start right arm halfway in its segment
right_arm.segment = 1  # tray->box
right_arm.s = 0.5

left_ee_x, left_ee_y = [], []
right_ee_x, right_ee_y = [], []

def init():
    global left_ee_x, left_ee_y, right_ee_x, right_ee_y
    left_ee_x, left_ee_y = [], []
    right_ee_x, right_ee_y = [], []
    left_line.set_data([], [])
    right_line.set_data([], [])
    left_path_line.set_data([], [])
    right_path_line.set_data([], [])
    collision_text.set_text("")
    return left_line, right_line, left_path_line, right_path_line, collision_text

def update(frame):
    global left_arm, right_arm, safe_distance_current

    # Left: always commit
    left_arm, left_points = left_arm.step_simulate()
    p0L, p1L, p2L = left_points

    # Right: simulate candidate step
    right_candidate, right_points_cand = right_arm.step_simulate()
    p0R_c, p1R_c, p2R_c = right_points_cand

    colliding_next, _ = arms_too_close(
        (p0L, p1L, p2L),
        (p0R_c, p1R_c, p2R_c),
        safe_distance_current,
    )

    if colliding_next:
        # Freeze right arm this frame (still continuous for left)
        p0R, p1R, p2R = right_arm.pose_from_current_state()
        right_line.set_alpha(0.4)
    else:
        right_arm = right_candidate
        p0R, p1R, p2R = p0R_c, p1R_c, p2R_c
        right_line.set_alpha(1.0)

    # Actual min distance for display
    colliding_now, min_dist_now = arms_too_close(
        (p0L, p1L, p2L),
        (p0R, p1R, p2R),
        safe_distance_current,
    )

    left_line.set_data([p0L[0], p1L[0], p2L[0]],
                       [p0L[1], p1L[1], p2L[1]])
    right_line.set_data([p0R[0], p1R[0], p2R[0]],
                        [p0R[1], p1R[1], p2R[1]])

    left_ee_x.append(p2L[0])
    left_ee_y.append(p2L[1])
    right_ee_x.append(p2R[0])
    right_ee_y.append(p2R[1])

    max_path_len = 800
    if len(left_ee_x) > max_path_len:
        del left_ee_x[0]; del left_ee_y[0]
    if len(right_ee_x) > max_path_len:
        del right_ee_x[0]; del right_ee_y[0]

    left_path_line.set_data(left_ee_x, left_ee_y)
    right_path_line.set_data(right_ee_x, right_ee_y)

    status = "COLLISION" if colliding_now else ""
    collision_text.set_text(
        f"min distance: {min_dist_now*1000:.1f} mm\n"
        f"threshold: {safe_distance_current*100:.1f} cm\n"
        f"{status}"
    )

    return left_line, right_line, left_path_line, right_path_line, collision_text

# =========================
# Slider for collision threshold
# =========================
ax_thresh = fig.add_axes([0.15, 0.05, 0.7, 0.03])
threshold_slider = Slider(
    ax=ax_thresh,
    label="Collision threshold [cm]",
    valmin=1.0,
    valmax=20.0,
    valinit=SAFE_DISTANCE_INIT * 100.0,
)

def update_threshold(val):
    global safe_distance_current
    safe_distance_current = threshold_slider.val / 100.0

threshold_slider.on_changed(update_threshold)

# =========================
# Run animation
# =========================
anim = FuncAnimation(
    fig,
    update,
    init_func=init,
    frames=2000,
    interval=20,
    blit=True,
)

plt.show()

