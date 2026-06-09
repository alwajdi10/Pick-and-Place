# cameras.py — assign to all 4 conveyor robots
import numpy as np
import cv2
import torch
import threading
from ultralytics import YOLO
from controller import Robot

TIME_STEP         = 32
QR_CONF_THRESHOLD = 0.6
QR_TYPES          = ["BOX_A", "BOX_B", "BOX_C"]

# ── Reference images ──────────────────────────────────────────────────────────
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

# ── YOLO ─────────────────────────────────────────────────────────────────────
DEVICE     = 0 if torch.cuda.is_available() else "cpu"
MODEL_PATH = r"C:\Users\HP\Downloads\best.pt"
model      = YOLO(MODEL_PATH)
model.to("cuda" if DEVICE == 0 else "cpu")

# ── Robot self-identification ─────────────────────────────────────────────────
robot    = Robot()
CAM_NAME = robot.getName()
print(f"[{CAM_NAME}] Started | device={'GPU' if DEVICE==0 else 'CPU'} "
      f"| classes: {model.names}")

# ── Devices ───────────────────────────────────────────────────────────────────
camera = robot.getDevice("camera")
if camera is None:
    raise RuntimeError(f"[{CAM_NAME}] 'camera' not found.")
camera.enable(TIME_STEP)
CAM_W, CAM_H = camera.getWidth(), camera.getHeight()
print(f"[{CAM_NAME}] Camera {CAM_W}x{CAM_H}")

emitter = robot.getDevice("emitter")
if emitter is None:
    raise RuntimeError(f"[{CAM_NAME}] 'emitter' not found.")
emitter.setChannel(2)

receiver = robot.getDevice("receiver")
if receiver is None:
    raise RuntimeError(f"[{CAM_NAME}] 'receiver' not found.")
receiver.enable(TIME_STEP)
receiver.setChannel(3)

# ── ORB classification ────────────────────────────────────────────────────────
def compare_crop_to_references(crop_gray):
    MIN_MATCHES = 10
    kp_crop, des_crop = _orb.detectAndCompute(crop_gray, None)
    if des_crop is None or len(kp_crop) == 0:
        print(f"[{CAM_NAME}][CLASSIFY] ORB: no keypoints")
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

    print(f"[{CAM_NAME}][CLASSIFY] ORB counts: {report}")
    if best_count >= MIN_MATCHES:
        print(f"[{CAM_NAME}][CLASSIFY] ✓ {best_type} ({best_count} matches)")
        return best_type
    print(f"[{CAM_NAME}][CLASSIFY] ✗ No confident match (best={best_count})")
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
            cv2.imwrite(os.path.join(save_dir, f"{CAM_NAME}_det_{i}.png"), crop)
        except Exception as e:
            print(f"[{CAM_NAME}][CLASSIFY] Save failed: {e}")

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
# _confirmed_qr has THREE meaningful states:
#   None  = no verdict yet — still scanning, box may not have arrived
#   False = scanned at least one frame, no QR found (updated every frame,
#           never latched — arm reads this as "no QR seen so far")
#   True  = QR confidently detected — LATCHED, never goes back to False
#
# Only True is a one-way latch. False just means "nothing yet this frame".
# This means the arm should only trust False after MIN_WAIT_STEPS (handled
# in arm controller), not immediately.
_lock           = threading.Lock()
_latest_frame   = None
_display_frame  = None
_frame_ready    = threading.Event()
_confirmed_qr   = None   # None → False (scanning) → True (latched)
_confirmed_type = None


def vision_worker():
    global _confirmed_qr, _display_frame, _confirmed_type

    while True:
        _frame_ready.wait()
        _frame_ready.clear()

        with _lock:
            frame    = _latest_frame.copy() if _latest_frame is not None else None
            qr_state = _confirmed_qr   # snapshot: None / False / True

        if frame is None:
            continue

        annotated = frame.copy()

        # ── YOLO runs every frame — bboxes always visible ─────────────────────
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
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                if conf >= QR_CONF_THRESHOLD:
                    high_conf = True

        # ── State transitions ─────────────────────────────────────────────────
        # True  is a one-way latch — never overwritten once set
        # False just means "scanned this frame, no confident QR" — keeps
        #       updating every frame so the arm knows scanning is active
        # None  → False on the very first processed frame
        with _lock:
            if qr_state is not True:
                # Not yet latched — update state based on this frame
                if high_conf:
                    # First confident hit: latch to True and classify
                    _confirmed_qr = True
                    print(f"[{CAM_NAME}] *** QR LATCHED (conf≥{QR_CONF_THRESHOLD}) ***")
                    det_type        = classify_qr_from_frame(frame, boxes)
                    _confirmed_type = det_type
                    print(f"[{CAM_NAME}] Type: {det_type or 'UNKNOWN'}")
                else:
                    # No QR this frame — mark as False (scanning, nothing found yet)
                    _confirmed_qr = False
            # If qr_state is True: do nothing — latch holds, no re-classification
            box_type = _confirmed_type

        # ── Banner ────────────────────────────────────────────────────────────
        if _confirmed_qr is True:
            cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 36), (0, 180, 0), -1)
            cv2.putText(annotated,
                        f"[{CAM_NAME}] QR LOCKED | type: {box_type or '?'}",
                        (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        elif high_conf:
            # high_conf but latch just fired this frame
            cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 36), (0, 180, 0), -1)
            cv2.putText(annotated,
                        f"[{CAM_NAME}] QR ≥{QR_CONF_THRESHOLD} | type: {box_type or '?'}",
                        (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        else:
            cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 36), (0, 0, 180), -1)
            cv2.putText(annotated,
                        f"[{CAM_NAME}] scanning... no QR ≥{QR_CONF_THRESHOLD}",
                        (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

        with _lock:
            _display_frame = annotated


threading.Thread(target=vision_worker, daemon=True).start()
print(f"[{CAM_NAME}] Vision thread started")

# ── Main loop ─────────────────────────────────────────────────────────────────
frame_count  = 0
FEED_EVERY_N = 3
verdict_sent = False

while robot.step(TIME_STEP) != -1:

    # ── RESET from arm ────────────────────────────────────────────────────────
    while receiver.getQueueLength() > 0:
        msg = receiver.getString()
        if msg == "RESET":
            with _lock:
                _confirmed_qr   = None
                _confirmed_type = None
            verdict_sent = False
            print(f"[{CAM_NAME}] Reset — ready for next box")
        receiver.nextPacket()

    # ── Feed frame ────────────────────────────────────────────────────────────
    frame_count += 1
    if frame_count % FEED_EVERY_N == 0:
        raw = camera.getImage()
        if raw is not None:
            img = np.frombuffer(raw, dtype=np.uint8).reshape((CAM_H, CAM_W, 4))
            with _lock:
                _latest_frame = img[:, :, :3]
            _frame_ready.set()

    # ── Display ───────────────────────────────────────────────────────────────
    with _lock:
        display = _display_frame.copy() if _display_frame is not None else None
    if display is not None:
        cv2.imshow(f"Camera — {CAM_NAME}", display)
    else:
        blank = np.zeros((240, 320, 3), dtype=np.uint8)
        cv2.putText(blank, f"{CAM_NAME} initializing...",
                    (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.imshow(f"Camera — {CAM_NAME}", blank)
    cv2.waitKey(1)

    # ── Send verdict — ONCE per cycle, never again ────────────────────────────
    with _lock:
        qr       = _confirmed_qr
        box_type = _confirmed_type

    if qr is True and not verdict_sent:
        msg = f"QR_FOUND:{box_type or 'UNKNOWN'}"
        emitter.send(msg.encode())
        verdict_sent = True
        print(f"[{CAM_NAME}] Sent '{msg}' → UR5e (will not send again this cycle)")