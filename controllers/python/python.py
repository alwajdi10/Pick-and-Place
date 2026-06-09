import numpy as np
import cv2
import torch
import threading
from ultralytics import YOLO
from controller import Robot, DistanceSensor

# ── Constants ────────────────────────────────────────────────────────────────
TIME_STEP = 32

WAITING       = 0
GRASPING      = 1
ROTATING      = 2
RELEASING     = 3
ROTATING_BACK = 4

TARGET_C      = [-1.88, -2.14, -2.38, -1.51]
TARGET_A      = [-2.0,   2.2,  -2.38, -1.51]
TARGET_B      = [-2.5,  -1.2,  -2.4,  -1.50]
TARGET_yellow = [-2.0,   2.2,  -2.38, -1.51]   # no QR on any visible face → bottom
TARGET_RED    = [-1.5,  -1.8,  -2.1,  -1.51]   # FIX #1: was missing → caused NameError crash

QR_CONF_THRESHOLD = 0.6   # first detection above this wins
QR_TYPES          = ["BOX_A", "BOX_B", "BOX_C"]

# ── Reference images — loaded once ───────────────────────────────────────────
QR_REFERENCE_PATHS = {
    "BOX_A": "C:/Users/HP/Documents/my_project/controllers/spawner/qrcode_BOX_A.png",
    "BOX_B": "C:/Users/HP/Documents/my_project/controllers/spawner/qrcode_BOX_B.png",
    "BOX_C": "C:/Users/HP/Documents/my_project/controllers/spawner/qrcode_BOX_C.png",
}

QR_REFERENCES = {}
for _bt, _path in QR_REFERENCE_PATHS.items():
    _img = cv2.imread(_path)
    if _img is None:
        print(f"[CLASSIFY] ⚠ Could not load reference: {_path}")
    else:
        QR_REFERENCES[_bt] = cv2.cvtColor(_img, cv2.COLOR_BGR2GRAY)
        print(f"[CLASSIFY] Loaded reference: {_bt}")

# ── ORB matcher ───────────────────────────────────────────────────────────────
_orb     = cv2.ORB_create(nfeatures=500)
_matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

# ── YOLO ──────────────────────────────────────────────────────────────────────
DEVICE     = 0 if torch.cuda.is_available() else "cpu"
MODEL_PATH = r"C:\Users\HP\Downloads\best.pt"

print(f"[arm] CUDA: {torch.cuda.is_available()} → {'GPU' if DEVICE == 0 else 'CPU'}")
model = YOLO(MODEL_PATH)
model.to("cuda" if DEVICE == 0 else "cpu")
print(f"[arm] Model loaded | classes: {model.names}")


# ── ORB classification ────────────────────────────────────────────────────────
def compare_crop_to_references(crop_gray):
    MIN_MATCHES = 10
    kp_crop, des_crop = _orb.detectAndCompute(crop_gray, None)
    if des_crop is None or len(kp_crop) == 0:
        print("[PALM][CLASSIFY] ORB: no keypoints in crop")
        return None

    best_type  = None
    best_count = 0
    report     = {}

    for box_type, ref_gray in QR_REFERENCES.items():
        ref_r           = cv2.resize(ref_gray, (crop_gray.shape[1], crop_gray.shape[0]))
        kp_ref, des_ref = _orb.detectAndCompute(ref_r, None)
        if des_ref is None or len(kp_ref) == 0:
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

    print(f"[PALM][CLASSIFY] ORB counts: {report}")
    if best_count >= MIN_MATCHES:
        print(f"[PALM][CLASSIFY] ✓ {best_type} ({best_count} matches)")
        return best_type
    print(f"[PALM][CLASSIFY] ✗ No confident match (best={best_count})")
    return None


def classify_qr_from_frame(frame, boxes):
    import os
    for i, box in enumerate(boxes):
        conf = float(box.conf[0].item())
        if conf < QR_CONF_THRESHOLD:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        h, w = frame.shape[:2]
        x1c = max(0, x1 - 15)
        y1c = max(0, y1 - 15)
        x2c = min(w, x2 + 15)
        y2c = min(h, y2 + 15)

        crop = frame[y1c:y2c, x1c:x2c]
        if crop.size == 0:
            continue

        save_dir = r"C:\Users\HP\Documents\my_project\qr_detections"
        try:
            os.makedirs(save_dir, exist_ok=True)
            cv2.imwrite(os.path.join(save_dir, f"palm_det_{i}.png"), crop)
        except Exception as e:
            print(f"[PALM][CLASSIFY] Save failed: {e}")

        crop_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        ch, cw = crop_gray.shape
        if ch < 200 or cw < 200:
            scale     = max(200 / ch, 200 / cw)
            crop_gray = cv2.resize(crop_gray,
                                   (int(cw * scale), int(ch * scale)),
                                   interpolation=cv2.INTER_CUBIC)

        result = compare_crop_to_references(crop_gray)
        if result is not None:
            return result
    return None


# ── Shared state ──────────────────────────────────────────────────────────────
_lock          = threading.Lock()
_latest_frame  = None
_display_frame = None
_frame_ready   = threading.Event()
_palm_qr       = None   # None / False / True — one-way latch
_qr_box_type   = None   # "BOX_A" / "BOX_B" / "BOX_C" / None


def vision_worker():
    global _palm_qr, _display_frame, _qr_box_type

    while True:
        _frame_ready.wait()
        _frame_ready.clear()

        with _lock:
            frame          = _latest_frame.copy() if _latest_frame is not None else None
            already_locked = _palm_qr is True

        if frame is None:
            continue

        annotated = frame.copy()

        # ── Already locked — skip YOLO, just update banner ───────────────────
        if already_locked:
            with _lock:
                box_type = _qr_box_type
            cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 36), (0, 180, 0), -1)
            cv2.putText(annotated,
                        f"[PALM] QR LOCKED | type: {box_type or 'classifying...'}",
                        (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            with _lock:
                _display_frame = annotated
            continue

        # ── YOLO inference ────────────────────────────────────────────────────
        results   = model(frame, device=DEVICE, imgsz=320, verbose=False, conf=0.4)
        boxes     = results[0].boxes
        high_conf = False

        if boxes is not None and len(boxes) > 0:
            for box in boxes:
                conf            = float(box.conf[0].item())
                cls_id          = int(box.cls[0].item())
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                label           = f"{model.names[cls_id]} {conf:.2f}"
                color           = (0, 255, 0) if conf >= QR_CONF_THRESHOLD else (0, 165, 255)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                cv2.putText(annotated, label, (x1, max(y1 - 8, 0)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
                if conf >= QR_CONF_THRESHOLD:
                    high_conf = True

        # ── Latch + classify on first confident detection ─────────────────────
        with _lock:
            if high_conf and _palm_qr is not True:
                _palm_qr     = True
                print(f"[PALM] *** QR LATCHED (conf≥{QR_CONF_THRESHOLD}) ***")
                det_type     = classify_qr_from_frame(frame, boxes)
                _qr_box_type = det_type
                print(f"[PALM] Type: {det_type or 'UNKNOWN'}")
            elif _palm_qr is None:
                _palm_qr = False
            box_type = _qr_box_type

        if high_conf or _palm_qr is True:
            cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 36), (0, 180, 0), -1)
            cv2.putText(annotated,
                        f"[PALM] QR ≥{QR_CONF_THRESHOLD} | type: {box_type or '?'}",
                        (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        else:
            cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 36), (0, 0, 180), -1)
            cv2.putText(annotated,
                        f"[PALM] scanning... no QR ≥{QR_CONF_THRESHOLD}",
                        (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

        with _lock:
            _display_frame = annotated


threading.Thread(target=vision_worker, daemon=True).start()
print("[arm] Palm vision thread started")

# ── Robot init ────────────────────────────────────────────────────────────────
robot = Robot()

emitter = robot.getDevice("emitter")
if emitter is None:
    raise RuntimeError("[arm] 'emitter' not found. Add Emitter to UR5e.")

def notify_spawner():
    emitter.setChannel(1)
    emitter.send("DONE".encode())
    print("[arm] → Spawner: DONE")

def notify_cameras_reset():
    emitter.setChannel(3)
    emitter.send("RESET".encode())
    print("[arm] → Cameras: RESET")

receiver_cams = robot.getDevice("receiver")
if receiver_cams is None:
    raise RuntimeError("[arm] 'receiver' not found. Add Receiver (ch=2) to UR5e.")
receiver_cams.enable(TIME_STEP)
receiver_cams.setChannel(2)

ur_motors = [robot.getDevice(n) for n in [
    "shoulder_lift_joint", "elbow_joint",
    "wrist_1_joint",       "wrist_2_joint",
]]
hand_motors = [robot.getDevice(n) for n in [
    "finger_1_joint_1", "finger_2_joint_1", "finger_middle_joint_1",
]]
for m in ur_motors:
    m.setVelocity(1.5)

distance_sensor = robot.getDevice("distance sensor")
if distance_sensor is None:
    raise RuntimeError("[arm] 'distance sensor' not found.")
distance_sensor.enable(TIME_STEP)
print(f"[arm] Distance sensor ready | value: {distance_sensor.getValue():.1f}")

position_sensor = robot.getDevice("wrist_1_joint_sensor")
if position_sensor is None:
    raise RuntimeError("[arm] 'wrist_1_joint_sensor' not found.")
position_sensor.enable(TIME_STEP)

camera = robot.getDevice("camera")
if camera is None:
    raise RuntimeError("[arm] 'camera' not found.")
camera.enable(TIME_STEP)
CAM_W, CAM_H = camera.getWidth(), camera.getHeight()
print(f"[arm] Palm camera ready: {CAM_W}x{CAM_H}")


# ── Helpers ───────────────────────────────────────────────────────────────────
def close_gripper():
    for m in hand_motors:
        m.setPosition(0.85)

def open_gripper():
    for m in hand_motors:
        m.setPosition(m.getMinPosition())

def move_arm(targets):
    for motor, pos in zip(ur_motors, targets):
        motor.setPosition(pos)

def home_arm():
    for m in ur_motors:
        m.setPosition(0.0)

def get_target_for_type(box_type):
    if box_type == "BOX_A": return TARGET_A
    if box_type == "BOX_B": return TARGET_B
    if box_type == "BOX_C": return TARGET_C
    print(f"[arm] ⚠ Unknown type '{box_type}' — defaulting TARGET_RED")
    return TARGET_RED   # FIX: was TARGET_C, unknown type now goes to red bin

def get_camera_frame():
    raw = camera.getImage()
    if raw is None:
        return None
    img = np.frombuffer(raw, dtype=np.uint8).reshape((CAM_H, CAM_W, 4))
    return img[:, :, :3]


# ── Main loop ─────────────────────────────────────────────────────────────────
state         = WAITING
counter       = 0
detected_qr   = None
detected_type = None
frame_count   = 0
FEED_EVERY_N  = 3

# FIX #4: Track how many steps the object has been in range so we don't
# act on a premature palm-False verdict before conveyor cameras can respond.
in_range_steps = 0
MIN_WAIT_STEPS = 15   # wait at least this many steps before accepting global_qr=False

# Combined verdict — True once ANY camera fires (first wins, rest ignored)
global_qr      = None
verdict_locked = False   # True after first camera message accepted

# FIX #3: Safety timeout for ROTATING state so the arm never gets stuck
# if wrist_1 never reaches the threshold.
rotating_steps = 0
MAX_ROTATING_STEPS = 150   # ~4.8 s at TIME_STEP=32 ms before forced release

while robot.step(TIME_STEP) != -1:

    dist  = distance_sensor.getValue()
    wrist = position_sensor.getValue()
    print(f"[arm] dist={dist:.1f} | wrist={wrist:.3f} | "
          f"state={state} | global_qr={global_qr} | type={detected_type}")

    # ── Messages from 4 conveyor cameras — FIRST WIN, REST IGNORED ───────────
    while receiver_cams.getQueueLength() > 0:
        msg = receiver_cams.getString()
        receiver_cams.nextPacket()

        if verdict_locked:
            print(f"[arm] Ignored late camera message: '{msg}'")
            continue

        print(f"[arm] Received: '{msg}'")
        if msg.startswith("QR_FOUND"):
            global_qr      = True
            verdict_locked = True
            parts = msg.split(":")
            if len(parts) == 2 and parts[1] not in ("UNKNOWN", ""):
                detected_type = parts[1]
            print(f"[arm] *** First camera verdict: QR=True | type={detected_type} "
                  f"— all further camera messages will be ignored ***")

    # ── Merge palm camera latch (also subject to first-win rule) ─────────────
    with _lock:
        palm      = _palm_qr
        palm_type = _qr_box_type

    if palm is True and not verdict_locked:
        global_qr      = True
        verdict_locked = True
        detected_type  = palm_type
        print(f"[arm] Palm camera wins | type={palm_type}")
    elif palm is False and global_qr is None:
        # FIX #4: Only accept a negative palm verdict after MIN_WAIT_STEPS
        # so conveyor cameras still have time to fire QR_FOUND.
        if in_range_steps >= MIN_WAIT_STEPS:
            global_qr = False
            print(f"[arm] Palm=False accepted after {in_range_steps} steps")

    # ── Feed palm camera to vision thread ─────────────────────────────────────
    frame_count += 1
    if frame_count % FEED_EVERY_N == 0:
        frame = get_camera_frame()
        if frame is not None:
            with _lock:
                _latest_frame = frame
            _frame_ready.set()

    # ── Display palm feed ─────────────────────────────────────────────────────
    with _lock:
        display = _display_frame.copy() if _display_frame is not None else None
    if display is not None:
        cv2.imshow("Palm Camera — UR5e Gripper", display)
    else:
        blank = np.zeros((240, 320, 3), dtype=np.uint8)
        cv2.putText(blank, "Palm cam initializing...",
                    (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.imshow("Palm Camera — UR5e Gripper", blank)
    cv2.waitKey(1)

    # ── State machine ─────────────────────────────────────────────────────────
    if counter > 0:
        counter -= 1
        continue   # FIX #2: Don't fall through to state logic while counting down

    if state == WAITING:
        if dist < 250:
            in_range_steps += 1   # count steps the object has been in range

            # FIX #4: Only proceed once verdict is locked (True or confirmed False)
            verdict_ready = verdict_locked or (global_qr is False and in_range_steps >= MIN_WAIT_STEPS)

            if verdict_ready:
                detected_qr = global_qr
                if not detected_qr:
                    detected_type = None
                state   = GRASPING
                counter = 15   # FIX #2: increased from 8 → give gripper time to close fully
                dest = f"cart {detected_type}" if detected_qr else "RED (no QR)"
                print(f"[arm] Object in range | QR={detected_qr} | "
                      f"type={detected_type} | → {dest}")
                close_gripper()
        else:
            in_range_steps = 0   # object left range, reset counter

    elif state == GRASPING:
        if detected_qr:
            target = get_target_for_type(detected_type)
            print(f"[arm] Moving → {detected_type} {target}")
            move_arm(target)
        else:
            print("[arm] No QR on any visible face → RED cart")
            move_arm(TARGET_RED)
        rotating_steps = 0   # reset timeout counter
        state = ROTATING

    elif state == ROTATING:
        rotating_steps += 1
        print(f"[arm] Waiting for wrist < -2.3 | current={wrist:.3f} | step={rotating_steps}")

        # FIX #3: Force release after timeout so arm is never stuck in ROTATING
        timed_out = rotating_steps >= MAX_ROTATING_STEPS
        if wrist < -2.3 or timed_out:
            if timed_out and wrist >= -2.3:
                print(f"[arm] ⚠ ROTATING timeout after {rotating_steps} steps — forcing release")
            counter = 15   # FIX #2: increased from 8 → give object time to drop
            state   = RELEASING
            print("[arm] Releasing …")
            open_gripper()

    elif state == RELEASING:
        home_arm()
        state = ROTATING_BACK
        print("[arm] Returning to home …")

    elif state == ROTATING_BACK:
        print(f"[arm] Waiting for wrist > -0.1 | current={wrist:.3f}")
        if wrist > -0.1:
            # ── Full reset for next box ───────────────────────────────────────
            detected_qr    = None
            detected_type  = None
            global_qr      = None
            verdict_locked = False
            in_range_steps = 0
            rotating_steps = 0
            with _lock:
                _palm_qr     = None
                _qr_box_type = None
            state = WAITING
            print("[arm] Ready — waiting for next object …")
            notify_spawner()        # ch1 → spawner
            notify_cameras_reset()  # ch3 → 4 conveyor cams