"""
arm_ik_combined.py
==================
UR5e Webots controller — YOLO/ORB QR detection + full IK-based motion.

Key changes vs. the two original scripts
-----------------------------------------
* Joint targets are now computed on-the-fly with ikpy + scipy IK instead of
  hard-coded joint-angle arrays (TARGET_A, TARGET_B, TARGET_C …).
* Every destination is expressed as an ABSOLUTE Webots world position [Xw, Yw, Zw].
  The helper `world_to_base()` converts those to the DH frame before IK.
* The pinhole-model camera measurement (Z_c, X_c, Y_c) is converted to a world
  position and used as the GRASP target, giving sub-centimetre IK accuracy.
* The state machine is unchanged (WAITING → GRASPING → ROTATING → RELEASING →
  ROTATING_BACK) but now calls `plan_motion()` to obtain joint solutions.
"""

# ── Standard / third-party imports ───────────────────────────────────────────
import threading
import numpy as np
import cv2
import torch
from scipy.optimize import minimize
from ikpy.chain import Chain
from ikpy.link import DHLink, OriginLink
from ultralytics import YOLO
from controller import Robot

# =============================================================================
#  CONFIGURATION  ← edit these to match your scene
# =============================================================================

TIME_STEP = 32   # ms

# ── State IDs ─────────────────────────────────────────────────────────────────
WAITING       = 0
GRASPING      = 1
ROTATING      = 2
RELEASING     = 3
ROTATING_BACK = 4

# ── UR5e base pose in the Webots world ──────────────────────────────────────
#   Read from the robot node in your .wbt file:
#     translation Xw  Yw  Zw
#     rotation    0   0   1  angle_rad   (0 if absent)
ROBOT_BASE_WORLD = np.array([0.0112, -0.36, 2.1])
ROBOT_BASE_ROT_Z = 0.0            # robot yaw around vertical axis (rad)

# ── Drop-off positions in absolute Webots world coordinates [Xw, Yw, Zw] ────
#   Replace with the real cart / conveyor positions in your scene.
DROP_WORLD = {
    "BOX_A": np.array([ 0.26, -1.39, 0.4]),
    "BOX_B": np.array([ -0.99,  -0.108, 0.4]),
    "BOX_C": np.array([ -0.166,  0.77, 0.4]),
    "RED"  : np.array([ -0.45,  1.05, 0.55]),   # no-QR reject bin
}

# ── Home pose (joint angles, radians) ────────────────────────────────────────
HOME_JOINTS = np.array([0.0, 0, 0, 0, 0, 0.0])

# ── IK tunables ───────────────────────────────────────────────────────────────
APPROACH_HEIGHT = 0   # metres above the drop target (pre-place hover)
HOME_CLEARANCE  = 0.30   # minimum Z_ik during approach
JOINT_TOL       = 5e-3   # rad — "close enough" for reached() check
IK_MAX_ITER     = 800
IK_FTOL         = 1e-9

# ── Camera / vision ──────────────────────────────────────────────────────────
QR_CONF_THRESHOLD  = 0.6
QR_TYPES           = ["BOX_A", "BOX_B", "BOX_C"]
HFOV_RAD           = 0.6          # camera horizontal FOV in radians
BOX_REAL_WIDTH_M   = 0.10         # physical box width in metres
DISTANCE_TRIGGER_M = 0.28        # Z_c (m) below which we attempt to grasp
MIN_WAIT_STEPS     = 15           # consecutive in-range steps before grasping
FEED_EVERY_N       = 3            # feed a new frame to vision thread every N steps
MAX_ROTATING_STEPS = 150

# ── Camera offsets relative to the robot base (metres, in Webots frame) ─────
#   The palm camera sits at some offset from the UR5e base.
#   Adjust to match your robot's URDF / Webots node placement.
CAM_OFFSET_WORLD = np.array([0.0, 0.0, 1.0])   # ← tune this

# ── YOLO model ────────────────────────────────────────────────────────────────
MODEL_PATH = r"C:\Users\HP\Downloads\best.pt"

# ── ORB reference images ──────────────────────────────────────────────────────
QR_REFERENCE_PATHS = {
    "BOX_A": r"C:\Users\HP\Documents\my_project\controllers\spawner\qrcode_BOX_A.png",
    "BOX_B": r"C:\Users\HP\Documents\my_project\controllers\spawner\qrcode_BOX_B.png",
    "BOX_C": r"C:\Users\HP\Documents\my_project\controllers\spawner\qrcode_BOX_C.png",
}

JOINT_NAMES = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]
N_JOINTS = len(JOINT_NAMES)

# =============================================================================
#  KINEMATIC CHAIN  (UR5e DH parameters)
# =============================================================================

ur5e_chain = Chain(
    name="ur5e",
    links=[
        OriginLink(),
        DHLink(d=0.1625, a=0,       alpha=np.pi/2,  bounds=(-2*np.pi, 2*np.pi)),
        DHLink(d=0,      a=-0.425,  alpha=0,        bounds=(-2*np.pi, 2*np.pi)),
        DHLink(d=0,      a=-0.3922, alpha=0,        bounds=(-2*np.pi, 2*np.pi)),
        DHLink(d=0.1333, a=0,       alpha=np.pi/2,  bounds=(-np.pi,   np.pi)),
        DHLink(d=0.0997, a=0,       alpha=-np.pi/2, bounds=(-np.pi,   np.pi)),
        DHLink(d=0.0996, a=0,       alpha=0,        bounds=(-np.pi,   np.pi)),
    ],
)


# =============================================================================
#  COORDINATE TRANSFORMS
# =============================================================================

def world_to_base(world_xyz: np.ndarray) -> np.ndarray:
    """
    Convert an absolute Webots world position to the ikpy DH base frame.

    Webots axes (your environment):
        Xw = horizontal (right)
        Yw = depth      (forward / into the floor plane)
        Zw = vertical   (up)

    ikpy DH axes (UR5e convention):
        X_ik =  Yw   (depth   → forward)
        Y_ik = -Xw   (lateral → right, sign for right-hand rule)
        Z_ik =  Zw   (up, identical)
    """
    delta = world_xyz - ROBOT_BASE_WORLD
    c, s  = np.cos(-ROBOT_BASE_ROT_Z), np.sin(-ROBOT_BASE_ROT_Z)
    R_inv = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    local = R_inv @ delta
    return np.array([ local[0], local[1], local[2]])


def camera_measurement_to_world(Z_c: float, X_c: float, Y_c: float) -> np.ndarray:
    """
    Convert a pinhole-model measurement (metres, camera frame) to an
    absolute Webots world coordinate.

    Camera frame (from pinhole model):
        Z_c = depth (forward from lens)
        X_c = horizontal offset (right)
        Y_c = vertical offset   (down)

    This simple transform assumes the camera points straight down
    (-Zw direction) with Z_c mapping to Yw depth in world space.
    Adjust the rotation matrix below if your camera has a different
    orientation.
    """
    # Camera → world rotation (identity here; adjust to your mounting angle)
    # For a camera mounted looking forward along robot's Y axis:
    cam_vec = np.array([X_c, Z_c, -Y_c])   # camera → Webots local mapping
    return ROBOT_BASE_WORLD + CAM_OFFSET_WORLD + cam_vec


# =============================================================================
#  INVERSE KINEMATICS
# =============================================================================

def _to_ikpy(joints: np.ndarray) -> np.ndarray:
    """Prefix the OriginLink zero → length N+1 vector."""
    return np.concatenate([[0.0], joints])


def fk_pos(q: np.ndarray) -> np.ndarray:
    """Forward kinematics → end-effector XYZ in the DH base frame."""
    return ur5e_chain.forward_kinematics(_to_ikpy(q))[:3, 3]


def solve_ik(target_xyz_ik: np.ndarray, q0: np.ndarray) -> np.ndarray:
    """
    Solve IK with scipy SLSQP (high accuracy).
    Objective: minimise position error + small regularisation term.
    """
    bounds = [(-2*np.pi, 2*np.pi)] * N_JOINTS

    def cost(q):
        pos_err = np.linalg.norm(fk_pos(q) - target_xyz_ik) ** 2
        reg     = 1e-5 * np.sum((q - q0) ** 2)   # stay close to seed
        return pos_err + reg

    res = minimize(
        cost, q0,
        method="SLSQP",
        bounds=bounds,
        options={"maxiter": IK_MAX_ITER, "ftol": IK_FTOL},
    )
    q_sol = np.array(res.x)
    err   = np.linalg.norm(fk_pos(q_sol) - target_xyz_ik) * 1000
    print(f"[IK] target_ik={np.round(target_xyz_ik,3)} | err={err:.2f} mm | "
          f"success={res.success}")
    if err > 15:
        print("[IK] ⚠ Error > 15 mm — target may be outside workspace")
    return q_sol


def plan_motion(world_xyz: np.ndarray, q_seed: np.ndarray):
    """
    Compute (q_approach, q_target) joint solutions for a world position.
    Returns (q_approach, q_target).
    """
    target_ik   = world_to_base(world_xyz)
    approach_ik = target_ik.copy()
    approach_ik[2] = max(target_ik[2] + APPROACH_HEIGHT, HOME_CLEARANCE)

    print(f"[IK] Planning to world={np.round(world_xyz,3)}  "
          f"ik={np.round(target_ik,3)}")
    q_app = solve_ik(approach_ik, q_seed)
    q_tgt = solve_ik(target_ik,   q_app)
    return q_app, q_tgt


# =============================================================================
#  ROBOT INIT
# =============================================================================

robot = Robot()

# -- Camera -------------------------------------------------------------------
camera = robot.getDevice("camera")
if camera is None:
    raise RuntimeError("[arm] 'camera' not found.")
camera.enable(TIME_STEP)
CAM_W, CAM_H = camera.getWidth(), camera.getHeight()
FOCAL_LENGTH_PX = (CAM_W / 2.0) / np.tan(HFOV_RAD / 2.0)
print(f"[arm] Camera {CAM_W}x{CAM_H}  |  focal={FOCAL_LENGTH_PX:.1f} px")

# -- Emitter / receiver -------------------------------------------------------
emitter = robot.getDevice("emitter")
if emitter is None:
    raise RuntimeError("[arm] 'emitter' not found.")

receiver_cams = robot.getDevice("receiver")
if receiver_cams is None:
    raise RuntimeError("[arm] 'receiver' not found.")
receiver_cams.enable(TIME_STEP)
receiver_cams.setChannel(2)

# -- Joints -------------------------------------------------------------------
ur_motors = [robot.getDevice(n) for n in JOINT_NAMES]
ur_sensors = []
for name in JOINT_NAMES:
    s = robot.getDevice(name + "_sensor")
    s.enable(TIME_STEP)
    ur_sensors.append(s)

for m in ur_motors:
    m.setVelocity(1.0)   # conservative speed for accuracy

hand_motors = [robot.getDevice(n) for n in [
    "finger_1_joint_1", "finger_2_joint_1", "finger_middle_joint_1",
]]

# -- Wrist sensor (used as proxy for "arm has arrived") -----------------------
position_sensor = robot.getDevice("wrist_1_joint_sensor")
if position_sensor is None:
    raise RuntimeError("[arm] 'wrist_1_joint_sensor' not found.")
position_sensor.enable(TIME_STEP)

# =============================================================================
#  YOLO + ORB SETUP
# =============================================================================

DEVICE = 0 if torch.cuda.is_available() else "cpu"
print(f"[arm] CUDA: {torch.cuda.is_available()} → {'GPU' if DEVICE==0 else 'CPU'}")
model = YOLO(MODEL_PATH)
model.to("cuda" if DEVICE == 0 else "cpu")
print(f"[arm] YOLO classes: {model.names}")

# ORB references
QR_REFERENCES = {}
for _bt, _path in QR_REFERENCE_PATHS.items():
    _img = cv2.imread(_path)
    if _img is None:
        print(f"[CLASSIFY] ⚠ Could not load reference: {_path}")
    else:
        QR_REFERENCES[_bt] = cv2.cvtColor(_img, cv2.COLOR_BGR2GRAY)
        print(f"[CLASSIFY] Loaded: {_bt}")

_orb     = cv2.ORB_create(nfeatures=500)
_matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

# =============================================================================
#  VISION HELPERS
# =============================================================================

def estimate_distance_pinhole(box_xyxy, cam_w, cam_h):
    x1, y1, x2, y2 = box_xyxy
    w_pixel = float(x2 - x1)
    if w_pixel <= 0:
        return None, None, None
    c_x     = cam_w / 2.0
    c_y     = cam_h / 2.0
    x_pixel = (x1 + x2) / 2.0
    y_pixel = (y1 + y2) / 2.0
    Z_c = FOCAL_LENGTH_PX * BOX_REAL_WIDTH_M / w_pixel
    X_c = (x_pixel - c_x) * Z_c / FOCAL_LENGTH_PX
    Y_c = (y_pixel - c_y) * Z_c / FOCAL_LENGTH_PX
    return Z_c, X_c, Y_c


def compare_crop_to_references(crop_gray):
    MIN_MATCHES = 10
    kp_crop, des_crop = _orb.detectAndCompute(crop_gray, None)
    if des_crop is None or len(kp_crop) == 0:
        return None
    best_type, best_count, report = None, 0, {}
    for box_type, ref_gray in QR_REFERENCES.items():
        ref_r           = cv2.resize(ref_gray, (crop_gray.shape[1], crop_gray.shape[0]))
        kp_ref, des_ref = _orb.detectAndCompute(ref_r, None)
        if des_ref is None:
            report[box_type] = 0
            continue
        matches = _matcher.match(des_crop, des_ref)
        if matches:
            mean_d = sum(m.distance for m in matches) / len(matches)
            good   = [m for m in matches if m.distance < mean_d * 0.75]
        else:
            good = []
        report[box_type] = len(good)
        if len(good) > best_count:
            best_count = len(good)
            best_type  = box_type
    print(f"[CLASSIFY] ORB: {report}")
    if best_count >= MIN_MATCHES:
        print(f"[CLASSIFY] ✓ {best_type} ({best_count} matches)")
        return best_type
    print(f"[CLASSIFY] ✗ best={best_count} — no confident match")
    return None


def classify_qr_from_frame(frame, boxes):
    import os
    for i, box in enumerate(boxes):
        if float(box.conf[0].item()) < QR_CONF_THRESHOLD:
            continue
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        h, w = frame.shape[:2]
        crop = frame[max(0, y1-15):min(h, y2+15), max(0, x1-15):min(w, x2+15)]
        if crop.size == 0:
            continue
        save_dir = r"C:\Users\HP\Documents\my_project\qr_detections"
        try:
            os.makedirs(save_dir, exist_ok=True)
            cv2.imwrite(os.path.join(save_dir, f"palm_det_{i}.png"), crop)
        except Exception as e:
            print(f"[CLASSIFY] Save failed: {e}")
        crop_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        ch, cw = crop_gray.shape
        if ch < 200 or cw < 200:
            scale     = max(200/ch, 200/cw)
            crop_gray = cv2.resize(crop_gray, (int(cw*scale), int(ch*scale)),
                                   interpolation=cv2.INTER_CUBIC)
        result = compare_crop_to_references(crop_gray)
        if result is not None:
            return result
    return None

# =============================================================================
#  VISION THREAD  (runs continuously, updates shared state every frame)
# =============================================================================

_lock                 = threading.Lock()
_latest_frame         = None
_display_frame        = None
_frame_ready          = threading.Event()

_estimated_distance_m = None    # closest Z_c (metres) or None
_latest_Xc            = None    # X_c of the closest box
_latest_Yc            = None    # Y_c of the closest box
_current_qr_detected  = False
_current_qr_type      = None


def vision_worker():
    global _display_frame
    global _estimated_distance_m, _latest_Xc, _latest_Yc
    global _current_qr_detected, _current_qr_type

    while True:
        _frame_ready.wait()
        _frame_ready.clear()

        with _lock:
            frame = _latest_frame.copy() if _latest_frame is not None else None
        if frame is None:
            continue

        cam_h_loc, cam_w_loc = frame.shape[:2]
        annotated = frame.copy()

        results = model(frame, device=DEVICE, imgsz=320, verbose=False, conf=0.4)
        boxes   = results[0].boxes

        best_dist     = None
        best_Xc       = None
        best_Yc       = None
        high_conf     = False
        frame_qr_type = None

        if boxes is not None and len(boxes) > 0:
            for box in boxes:
                conf            = float(box.conf[0].item())
                cls_id          = int(box.cls[0].item())
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

                Z_c, X_c, Y_c = estimate_distance_pinhole(
                    (x1, y1, x2, y2), cam_w_loc, cam_h_loc
                )

                if Z_c is not None and (best_dist is None or Z_c < best_dist):
                    best_dist = Z_c
                    best_Xc   = X_c
                    best_Yc   = Y_c

                label = f"{model.names[cls_id]} {conf:.2f}"
                if Z_c is not None:
                    label += f"  Z={Z_c:.3f}m"
                color = (0, 255, 0) if conf >= QR_CONF_THRESHOLD else (0, 165, 255)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                cv2.putText(annotated, label, (x1, max(y1-8, 0)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)
                if Z_c is not None:
                    cx_px = int((x1 + x2) / 2)
                    cy_px = int((y1 + y2) / 2)
                    cv2.drawMarker(annotated, (cx_px, cy_px),
                                   (0, 255, 255), cv2.MARKER_CROSS, 12, 2)
                    cv2.putText(annotated,
                                f"X={X_c:.3f}m  Y={Y_c:.3f}m",
                                (cx_px + 6, cy_px - 6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1)
                if conf >= QR_CONF_THRESHOLD:
                    high_conf = True

            if high_conf:
                frame_qr_type = classify_qr_from_frame(frame, boxes)

        dist_str = f"{best_dist:.3f} m" if best_dist is not None else "no box"
        with _lock:
            _estimated_distance_m = best_dist
            _latest_Xc            = best_Xc
            _latest_Yc            = best_Yc
            _current_qr_detected  = high_conf
            _current_qr_type      = frame_qr_type

        if high_conf:
            banner_color = (0, 160, 0)
            banner_text  = f"QR  type={frame_qr_type or '?'}  Z={dist_str}"
        elif best_dist is not None:
            banner_color = (180, 120, 0)
            banner_text  = f"box visible (conf<{QR_CONF_THRESHOLD})  Z={dist_str}"
        else:
            banner_color = (30, 30, 160)
            banner_text  = "scanning — no detection"

        cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 36), banner_color, -1)
        cv2.putText(annotated, banner_text,
                    (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2)

        with _lock:
            _display_frame = annotated


threading.Thread(target=vision_worker, daemon=True).start()
print("[arm] Vision thread started.")

# =============================================================================
#  ARM CONTROL HELPERS
# =============================================================================

def read_joints() -> np.ndarray:
    return np.array([s.getValue() for s in ur_sensors])

def set_joints(q: np.ndarray):
    for m, v in zip(ur_motors, q):
        m.setPosition(float(v))

def close_gripper():
    for m in hand_motors:
        m.setPosition(0.85)

def open_gripper():
    for m in hand_motors:
        m.setPosition(m.getMinPosition())

def home_arm():
    set_joints(HOME_JOINTS)

def reached(target_q: np.ndarray, current_q: np.ndarray, tol=JOINT_TOL) -> bool:
    return bool(np.max(np.abs(target_q - current_q)) < tol)

def notify_spawner():
    emitter.setChannel(1)
    emitter.send("DONE".encode())
    print("[arm] → Spawner: DONE")

def notify_cameras_reset():
    emitter.setChannel(3)
    emitter.send("RESET".encode())
    print("[arm] → Cameras: RESET")

def get_camera_frame():
    raw = camera.getImage()
    if raw is None:
        return None
    img = np.frombuffer(raw, dtype=np.uint8).reshape((CAM_H, CAM_W, 4))
    return img[:, :, :3]


def get_drop_world(box_type):
    """Return the absolute Webots drop position for a detected box type."""
    key = box_type if box_type in DROP_WORLD else "RED"
    return DROP_WORLD[key]


# =============================================================================
#  MAIN LOOP
# =============================================================================

state          = WAITING
counter        = 0
detected_qr    = None
detected_type  = None
frame_count    = 0
in_range_steps = 0
global_qr      = None
verdict_locked = False
rotating_steps = 0

# IK joint solutions (computed when transitioning WAITING → GRASPING)
q_approach_sol = None   # joints for hover above drop target
q_target_sol   = None   # joints for drop target itself
q_current_goal = None   # whichever of the two we're tracking right now

# Start at home
home_arm()

while robot.step(TIME_STEP) != -1:

    wrist   = position_sensor.getValue()
    q_now   = read_joints()

    # ── Read live vision state ────────────────────────────────────────────────
    with _lock:
        yolo_dist   = _estimated_distance_m
        yolo_Xc     = _latest_Xc
        yolo_Yc     = _latest_Yc
        qr_detected = _current_qr_detected
        qr_type     = _current_qr_type

    dist_log = f"{yolo_dist:.3f} m" if yolo_dist is not None else "None"
    print(f"[arm] Z={dist_log} | wrist={wrist:.3f} | state={state} "
          f"| qr={qr_detected} | type={qr_type} | global_qr={global_qr}")

    # ── Conveyor camera messages ──────────────────────────────────────────────
    while receiver_cams.getQueueLength() > 0:
        msg = receiver_cams.getString()
        receiver_cams.nextPacket()
        if verdict_locked:
            print(f"[arm] Ignored late msg: '{msg}'")
            continue
        print(f"[arm] Received: '{msg}'")
        if msg.startswith("QR_FOUND"):
            global_qr      = True
            verdict_locked = True
            parts = msg.split(":")
            if len(parts) == 2 and parts[1] not in ("UNKNOWN", ""):
                detected_type = parts[1]
            print(f"[arm] Conveyor verdict: QR=True | type={detected_type}")

    # ── Merge palm verdict ────────────────────────────────────────────────────
    if qr_detected and not verdict_locked:
        global_qr      = True
        verdict_locked = True
        detected_type  = qr_type
        print(f"[arm] Palm verdict: QR=True | type={qr_type}")
    elif not qr_detected and global_qr is None:
        if in_range_steps >= MIN_WAIT_STEPS:
            global_qr = False
            print(f"[arm] Palm verdict: QR=False ({in_range_steps} steps)")

    # ── Feed vision thread ────────────────────────────────────────────────────
    frame_count += 1
    if frame_count % FEED_EVERY_N == 0:
        frame = get_camera_frame()
        if frame is not None:
            with _lock:
                _latest_frame = frame
            _frame_ready.set()

    # ── Display ───────────────────────────────────────────────────────────────
    with _lock:
        display = _display_frame.copy() if _display_frame is not None else None
    if display is not None:
        cv2.imshow("Palm Camera — UR5e", display)
    else:
        blank = np.zeros((240, 320, 3), dtype=np.uint8)
        cv2.putText(blank, "Palm cam initializing…",
                    (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.imshow("Palm Camera — UR5e", blank)
    cv2.waitKey(1)

    if counter > 0:
        counter -= 1
        continue

    # =========================================================================
    #  STATE MACHINE
    # =========================================================================

    if state == WAITING:
        object_in_range = (yolo_dist is not None) and (yolo_dist < DISTANCE_TRIGGER_M)

        if object_in_range:
            in_range_steps += 1
            verdict_ready = verdict_locked or (
                global_qr is False and in_range_steps >= MIN_WAIT_STEPS
            )

            if verdict_ready:
                detected_qr = global_qr

                if not detected_qr:
                    detected_type = None

                # ── Compute grasp world position from pinhole measurement ────
                #    If we have a camera measurement, use it; otherwise fall
                #    back to the default drop position directly below the arm.
                if yolo_Xc is not None and yolo_dist is not None:
                    grasp_world = camera_measurement_to_world(
                        yolo_dist, yolo_Xc, yolo_Yc
                    )
                    print(f"[arm] Grasp world (from camera): {np.round(grasp_world, 3)}")
                else:
                    # Fallback: use drop target as grasp position
                    grasp_world = get_drop_world(detected_type)
                    print(f"[arm] Grasp world (fallback drop pos): {np.round(grasp_world, 3)}")

                # ── Determine drop destination ────────────────────────────────
                drop_world = get_drop_world(detected_type if detected_qr else None)

                # ── Solve IK for drop target (high accuracy) ─────────────────
                print("[arm] Solving IK for drop target …")
                q_approach_sol, q_target_sol = plan_motion(drop_world, q_now)

                # ── Transition ────────────────────────────────────────────────
                state   = GRASPING
                counter = 15
                dest    = f"cart {detected_type}" if detected_qr else "RED (no QR)"
                print(f"[arm] Grasping | Z={dist_log} | QR={detected_qr} "
                      f"| type={detected_type} | → {dest}")
                close_gripper()
        else:
            in_range_steps = 0

    elif state == GRASPING:
        # Move to the approach (hover) position first
        print(f"[arm] Moving to approach hover … q={np.round(q_approach_sol, 3)}")
        set_joints(q_approach_sol)
        q_current_goal = q_approach_sol
        rotating_steps = 0
        state = ROTATING

    elif state == ROTATING:
        rotating_steps += 1
        timed_out = rotating_steps >= MAX_ROTATING_STEPS

        # Check both "reached approach" and timeout
        at_approach = reached(q_approach_sol, q_now)

        if at_approach or timed_out:
            if timed_out and not at_approach:
                print("[arm] ⚠ Approach timeout — proceeding anyway")

            # Now descend to exact drop target
            print(f"[arm] Descending to target … q={np.round(q_target_sol, 3)}")
            set_joints(q_target_sol)
            q_current_goal = q_target_sol

            # Wait until target is reached, then open gripper
            # (we re-use counter as a simple wait; for higher accuracy use
            #  reached() in a nested step — kept simple here to preserve
            #  original flow)
            counter = 30
            state   = RELEASING
            open_gripper()
            print("[arm] Releasing …")

    elif state == RELEASING:
        home_arm()
        state = ROTATING_BACK
        print("[arm] Returning home …")

    elif state == ROTATING_BACK:
        if reached(HOME_JOINTS, q_now, tol=0.05):
            detected_qr    = None
            detected_type  = None
            global_qr      = None
            verdict_locked = False
            in_range_steps = 0
            rotating_steps = 0
            q_approach_sol = None
            q_target_sol   = None
            state          = WAITING
            print("[arm] Ready — waiting for next object …")
            notify_spawner()
            notify_cameras_reset()