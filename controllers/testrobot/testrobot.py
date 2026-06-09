import numpy as np
import cv2
import torch
import threading
from pyzbar.pyzbar import decode as pyzbar_decode   # ← NEW: replaces cv2.QRCodeDetector
from ultralytics import YOLO
from controller import Robot   # only Robot needed — devices come from robot.getDevice()

# ── Constants ────────────────────────────────────────────────────────────────
TIME_STEP = 32

WAITING       = 0
GRASPING      = 1
ROTATING      = 2
RELEASING     = 3
ROTATING_BACK = 4

TARGET_BLUE = [-1.88, -2.14, -2.38, -1.51]
TARGET_RED  = [-2.0,   2.2,  -2.38, -1.51]

# ── Dual confidence thresholds (one per class) ────────────────────────────────
QR_CONF_THRESHOLD  = 0.5   # confidence to latch a QR-code detection
BOX_CONF_THRESHOLD = 0.4   # confidence to draw a box detection

# Known QR types the spawner generates
QR_TYPES = ["BOX_A", "BOX_B", "BOX_C"]

# ── Reference QR images — ground truth for classification ────────────────────
# pyzbar decodes each reference image once at startup. The resulting strings
# become the canonical signatures we compare camera crops against.
QR_REFERENCE_PATHS = {
    "BOX_A": "C:/Users/HP/Documents/my_project/controllers/spawner/qrcode_BOX_A.png",
    "BOX_B": "C:/Users/HP/Documents/my_project/controllers/spawner/qrcode_BOX_B.png",
    "BOX_C": "C:/Users/HP/Documents/my_project/controllers/spawner/qrcode_BOX_C.png",
}

# ── YOLO ─────────────────────────────────────────────────────────────────────
DEVICE     = 0 if torch.cuda.is_available() else "cpu"
MODEL_PATH = r"C:\Users\HP\Downloads\best(2).pt"   # ← UPDATED model

print(f"[arm] CUDA: {torch.cuda.is_available()} → {'GPU' if DEVICE==0 else 'CPU'}")
model = YOLO(MODEL_PATH)
model.to("cuda" if DEVICE == 0 else "cpu")
print(f"[arm] Model loaded | classes: {model.names}")

# ── Resolve class indices dynamically from model.names ───────────────────────
# The new model has both a QR-code class and a box class.
# We identify them by checking whether the class name contains 'qr' or 'box'.
def _resolve_class_indices():
    qr_ids  = []
    box_ids = []
    for idx, name in model.names.items():
        n = name.lower()
        if "qr" in n:
            qr_ids.append(idx)
        elif "box" in n:
            box_ids.append(idx)
    print(f"[arm] QR class indices : {qr_ids}  → {[model.names[i] for i in qr_ids]}")
    print(f"[arm] Box class indices: {box_ids} → {[model.names[i] for i in box_ids]}")
    return set(qr_ids), set(box_ids)

QR_CLASS_IDS, BOX_CLASS_IDS = _resolve_class_indices()

# ── pyzbar QR classifier (replaces cv2.QRCodeDetector) ───────────────────────
def classify_qr_from_frame(frame, boxes):
    """
    Given the raw BGR frame and YOLO boxes, iterates only over QR-class
    detections (conf ≥ QR_CONF_THRESHOLD), crops each one and decodes it
    with pyzbar. Returns the matched QR_TYPE string or None if unreadable.
    Saves every crop to disk for inspection.
    """
    import os

    for i, box in enumerate(boxes):
        cls_id = int(box.cls[0].item())
        conf   = float(box.conf[0].item())

        # Only process detections that belong to a QR class
        if cls_id not in QR_CLASS_IDS:
            continue
        if conf < QR_CONF_THRESHOLD:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

        # Add a small margin so the QR border is fully included
        margin = 10
        h, w   = frame.shape[:2]
        x1c = max(0, x1 - margin)
        y1c = max(0, y1 - margin)
        x2c = min(w, x2 + margin)
        y2c = min(h, y2 + margin)

        crop = frame[y1c:y2c, x1c:x2c]
        if crop.size == 0:
            continue

        # Save the exact detection crop for debugging
        save_path = rf"C:\Users\HP\Documents\my_project\qr_detections\detection_{i}.png"
        try:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            cv2.imwrite(save_path, crop)
            print(f"[CLASSIFY] Saved QR crop → {save_path}")
        except Exception as e:
            print(f"[CLASSIFY] Could not save crop: {e}")

        # ── pyzbar decode — try BGR crop first, then grayscale ────────────────
        decoded_objects = pyzbar_decode(crop)
        if not decoded_objects:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            decoded_objects = pyzbar_decode(gray)

        if decoded_objects:
            for obj in decoded_objects:
                decoded_text = obj.data.decode("utf-8").strip().upper()
                print(f"[CLASSIFY] pyzbar decoded: '{decoded_text}'")
                for box_type in QR_TYPES:
                    if box_type in decoded_text:
                        print(f"[CLASSIFY] ✓ Matched box type: {box_type}")
                        return box_type
                # Decoded something but doesn't match known types
                print(f"[CLASSIFY] ⚠ Decoded but unknown type: '{decoded_text}'")
                return decoded_text
        else:
            print(f"[CLASSIFY] pyzbar could not decode crop (conf={conf:.2f})")

    return None   # no readable QR found in any box


# ── Shared state ──────────────────────────────────────────────────────────────
_lock          = threading.Lock()
_latest_frame  = None
_display_frame = None
_frame_ready   = threading.Event()
_palm_qr       = None    # None / False / True — one-way latch
_qr_box_type   = None    # "BOX_A" / "BOX_B" / "BOX_C" / None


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

        # ── Skip YOLO if already locked ───────────────────────────────────────
        if already_locked:
            with _lock:
                box_type = _qr_box_type
            cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 36), (0, 180, 0), -1)
            cv2.putText(annotated,
                        f"[PALM] QR LOCKED → BLUE | type: {box_type or 'decoding...'}",
                        (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            with _lock:
                _display_frame = annotated
            continue

        # ── YOLO inference ────────────────────────────────────────────────────
        # Run with the lowest of the two thresholds so both classes pass through.
        # Per-class filtering is handled below.
        results   = model(frame, device=DEVICE, imgsz=320, verbose=False,
                          conf=min(QR_CONF_THRESHOLD, BOX_CONF_THRESHOLD) * 0.8)
        boxes     = results[0].boxes
        qr_high_conf = False   # True only when a QR class box clears QR_CONF_THRESHOLD

        if boxes is not None and len(boxes) > 0:
            for box in boxes:
                conf    = float(box.conf[0].item())
                cls_id  = int(box.cls[0].item())
                is_qr   = cls_id in QR_CLASS_IDS
                is_box  = cls_id in BOX_CLASS_IDS

                # Apply class-specific threshold for drawing
                threshold = QR_CONF_THRESHOLD if is_qr else BOX_CONF_THRESHOLD
                color     = (0, 255, 0) if conf >= threshold else (0, 165, 255)

                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                label = f"{model.names[cls_id]} {conf:.2f}"
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                cv2.putText(annotated, label, (x1, max(y1 - 8, 0)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

                # Only QR class at ≥ QR_CONF_THRESHOLD triggers the latch
                if is_qr and conf >= QR_CONF_THRESHOLD:
                    qr_high_conf = True

        # ── Update latch + classify if newly confirmed ────────────────────────
        with _lock:
            if qr_high_conf and _palm_qr is not True:
                _palm_qr = True
                print(f"[PALM] *** QR LATCHED (conf≥{QR_CONF_THRESHOLD}) ***")
                # Classify box type from this exact detection frame
                detected_type = classify_qr_from_frame(frame, boxes)
                _qr_box_type  = detected_type
                print(f"[PALM] Box type determined: {detected_type or 'UNKNOWN'}")
            elif _palm_qr is None:
                _palm_qr = False

            box_type = _qr_box_type

        # ── Banner ────────────────────────────────────────────────────────────
        if qr_high_conf or _palm_qr is True:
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

# ── Emitter ch1 → Supervisor spawner ("DONE") ────────────────────────────────
emitter = robot.getDevice("emitter")
if emitter is None:
    raise RuntimeError("[arm] 'emitter' not found. Add one Emitter to UR5e in scene tree.")

# Helper functions that switch channel before sending
def notify_spawner():
    """Sends DONE to Supervisor on channel 1."""
    emitter.setChannel(1)
    emitter.send("DONE".encode())
    print("[arm] → Spawner: DONE")

def notify_cameras_reset():
    """Sends RESET to all 4 conveyor cameras on channel 3."""
    emitter.setChannel(3)
    emitter.send("RESET".encode())
    print("[arm] → Cameras: RESET")

# ── Receiver ch2 ← 4 conveyor cameras ("QR_FOUND") ───────────────────────────
receiver_cams = robot.getDevice("receiver")
if receiver_cams is None:
    raise RuntimeError("[arm] 'receiver' not found. Add Receiver (ch=2) to UR5e.")
receiver_cams.enable(TIME_STEP)
receiver_cams.setChannel(2)

# ── Arm motors ────────────────────────────────────────────────────────────────
ur_motors = [robot.getDevice(n) for n in [
    "shoulder_lift_joint", "elbow_joint",
    "wrist_1_joint",       "wrist_2_joint",
]]
hand_motors = [robot.getDevice(n) for n in [
    "finger_1_joint_1", "finger_2_joint_1", "finger_middle_joint_1",
]]
for m in ur_motors:
    m.setVelocity(1.5)

# ── Sensors ───────────────────────────────────────────────────────────────────
distance_sensor = robot.getDevice("distance sensor")
if distance_sensor is None:
    print("[arm] FATAL: 'distance sensor' not found.")
    print("[arm] Check the exact device name in your UR5e scene tree node.")
    raise RuntimeError("Distance sensor not found.")
distance_sensor.enable(TIME_STEP)
print(f"[arm] Distance sensor ready | current value: {distance_sensor.getValue()}")


position_sensor = robot.getDevice("wrist_1_joint_sensor")
if position_sensor is None:
    raise RuntimeError("[arm] 'wrist_1_joint_sensor' not found.")
position_sensor.enable(TIME_STEP)

# ── Palm camera ───────────────────────────────────────────────────────────────
camera = robot.getDevice("camera")
if camera is None:
    print("[arm] FATAL: 'camera' not found on UR5e.")
    print("[arm] Check the exact camera name in your UR5e scene tree node.")
    raise RuntimeError("Camera not found.")
camera.enable(TIME_STEP)
CAM_W, CAM_H = camera.getWidth(), camera.getHeight()
print(f"[arm] Palm camera ready: {CAM_W}x{CAM_H}")

# ── Helpers ───────────────────────────────────────────────────────────────────
def close_gripper():
    for m in hand_motors: m.setPosition(0.85)

def open_gripper():
    for m in hand_motors: m.setPosition(m.getMinPosition())

def move_arm(targets):
    for motor, pos in zip(ur_motors, targets): motor.setPosition(pos)

def home_arm():
    for m in ur_motors: m.setPosition(0.0)

def get_camera_frame():
    raw = camera.getImage()
    if raw is None:
        return None
    img = np.frombuffer(raw, dtype=np.uint8).reshape((CAM_H, CAM_W, 4))
    return img[:, :, :3]   # BGRA → BGR

# ── Main loop ─────────────────────────────────────────────────────────────────
state        = WAITING
counter      = 0
detected_qr  = None
detected_type = None   # BOX_A / BOX_B / BOX_C / None
frame_count  = 0
FEED_EVERY_N = 3

global_qr    = None   # combined verdict from all 5 cameras

while robot.step(TIME_STEP) != -1:

    dist  = distance_sensor.getValue()
    wrist = position_sensor.getValue()
    print(f"[arm] dist={dist:.1f} | wrist={wrist:.3f} | state={state} | global_qr={global_qr}")

    # ── Read messages from the 4 conveyor cameras ─────────────────────────────
    while receiver_cams.getQueueLength() > 0:
        msg = receiver_cams.getString()
        print(f"[arm] Received from conveyor cam: '{msg}'")
        if msg == "QR_FOUND" and global_qr is not True:
            global_qr = True
            print("[arm] QR_FOUND from conveyor camera → BLUE cart")
        receiver_cams.nextPacket()

    # ── Merge palm camera latch into global verdict ───────────────────────────
    with _lock:
        palm      = _palm_qr
        palm_type = _qr_box_type

    if palm is True and global_qr is not True:
        global_qr    = True
        detected_type = palm_type
        print(f"[arm] Palm confirmed QR → BLUE | type={palm_type}")
    elif palm is False and global_qr is None:
        global_qr = False   # tentative — conveyor cam can still override

    # ── Feed palm camera frames to vision thread ──────────────────────────────
    frame_count += 1
    if frame_count % FEED_EVERY_N == 0:
        frame = get_camera_frame()
        if frame is not None:
            with _lock:
                _latest_frame = frame
            _frame_ready.set()

    # ── Display palm feed — always show even when no detection yet ────────────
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
    if counter <= 0:

        if state == WAITING:
            if dist < 200 and global_qr is not None:
                detected_qr   = global_qr
                detected_type = palm_type if global_qr else None
                state         = GRASPING
                counter       = 8
                dest          = "BLUE" if detected_qr else "RED (no QR — bottom face)"
                print(f"[arm] Object in range | verdict={dest} | type={detected_type} | Grasping …")
                close_gripper()

        elif state == GRASPING:
            if detected_qr:
                print(f"[arm] QR confirmed ({detected_type}) → BLUE cart")
                move_arm(TARGET_BLUE)
            else:
                print("[arm] No QR on any visible face → RED cart")
                move_arm(TARGET_RED)
            state = ROTATING

        elif state == ROTATING:
            if wrist < -2.3:
                counter = 8
                state   = RELEASING
                print("[arm] Releasing …")
                open_gripper()

        elif state == RELEASING:
            home_arm()
            state = ROTATING_BACK
            print("[arm] Returning to home …")

        elif state == ROTATING_BACK:
            if wrist > -0.1:
                detected_qr   = None
                detected_type = None
                global_qr     = None

                with _lock:
                    _palm_qr     = None
                    _qr_box_type = None

                state = WAITING
                print("[arm] Ready — waiting for next object …")

                notify_spawner()        # channel 1 → spawner
                notify_cameras_reset()  # channel 3 → 4 conveyor cams

    counter -= 1