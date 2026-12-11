import math
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import pyautogui


SCROLL_SPEED = 300
SCROLL_DELAY = 1
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

MODEL_DIR = Path(__file__).resolve().parent / "models"
PACKAGE_DIR = MODEL_DIR / "mediapipe_hand-onnx-float"
DETECTOR_PATH = PACKAGE_DIR / "hand_detector_onnx" / "hand_detector.onnx"
LANDMARK_PATH = PACKAGE_DIR / "hand_landmark_detector_onnx" / "hand_landmark_detector.onnx"
ANCHORS_PATH = MODEL_DIR / "anchors_palm.npy"
ANCHORS_URL = "https://raw.githubusercontent.com/zmurez/MediaPipePyTorch/master/anchors_palm.npy"

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (5, 6), (6, 7), (7, 8),
    (9, 10), (10, 11), (11, 12),
    (13, 14), (14, 15), (15, 16),
    (17, 18), (18, 19), (19, 20),
    (0, 5), (5, 9), (9, 13), (13, 17), (0, 17),
]


def ensure_anchors():
    if ANCHORS_PATH.exists():
        return

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(ANCHORS_URL, ANCHORS_PATH)


def resize_and_pad_rgb(frame, size=256):
    height, width = frame.shape[:2]
    scale = min(size / height, size / width)
    resized_width = int(width * scale)
    resized_height = int(height * scale)
    resized = cv2.resize(frame, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)

    top = (size - resized_height) // 2
    bottom = size - resized_height - top
    left = (size - resized_width) // 2
    right = size - resized_width - left
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(0, 0, 0)
    )

    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    chw = np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0
    return np.expand_dims(chw, axis=0), scale, (left, top)


def intersection_over_union(box_a, box_b):
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)

    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def non_max_suppression(boxes, scores, score_threshold=0.75, iou_threshold=0.3):
    indices = np.where(scores >= score_threshold)[0]
    indices = indices[np.argsort(-scores[indices])]
    selected = []

    while len(indices) > 0:
        current = indices[0]
        selected.append(current)
        if len(indices) == 1:
            break

        remaining = indices[1:]
        keep = [
            index
            for index in remaining
            if intersection_over_union(boxes[current], boxes[index]) <= iou_threshold
        ]
        indices = np.asarray(keep, dtype=np.int64)

    return selected


def decode_detections(raw_coords, raw_scores, anchors, frame_shape, pad_scale):
    logits = np.clip(raw_scores[0, :, 0], -100.0, 100.0)
    scores = np.empty_like(logits)
    positive = logits >= 0
    scores[positive] = 1.0 / (1.0 + np.exp(-logits[positive]))
    negative_exp = np.exp(logits[~positive])
    scores[~positive] = negative_exp / (1.0 + negative_exp)

    coords = raw_coords[0].reshape(-1, 9, 2)
    anchor_offsets = anchors[:, 0, :] * 256.0
    anchor_scales = anchors[:, 1, :]

    coords = coords * anchor_scales[:, None, :]
    offset_mask = (np.arange(coords.shape[1]) != 1)[None, :, None]
    coords = coords + anchor_offsets[:, None, :] * offset_mask

    boxes = np.empty((coords.shape[0], 4), dtype=np.float32)
    xc = coords[:, 0, 0]
    yc = coords[:, 0, 1]
    width = coords[:, 1, 0]
    height = coords[:, 1, 1]
    boxes[:, 0] = xc - width / 2.0
    boxes[:, 1] = yc - height / 2.0
    boxes[:, 2] = xc + width / 2.0
    boxes[:, 3] = yc + height / 2.0

    keypoints = coords[:, 2:, :]

    selected_indices = non_max_suppression(boxes, scores)
    if not selected_indices:
        return None

    index = selected_indices[0]
    scale, (pad_left, pad_top) = pad_scale
    frame_height, frame_width = frame_shape[:2]

    box = boxes[index].copy()
    box[[0, 2]] = (box[[0, 2]] - pad_left) / scale
    box[[1, 3]] = (box[[1, 3]] - pad_top) / scale

    kp = keypoints[index].copy()
    kp[:, 0] = (kp[:, 0] - pad_left) / scale
    kp[:, 1] = (kp[:, 1] - pad_top) / scale

    box = np.clip(box, [0, 0, 0, 0], [frame_width, frame_height, frame_width, frame_height])
    kp[:, 0] = np.clip(kp[:, 0], 0, frame_width)
    kp[:, 1] = np.clip(kp[:, 1], 0, frame_height)
    return box, kp


def compute_hand_roi(box, keypoints):
    x1, y1, x2, y2 = box
    xc = (x1 + x2) / 2.0
    yc = (y1 + y2) / 2.0
    width = x2 - x1
    height = y2 - y1

    wrist = keypoints[0]
    middle_finger = keypoints[2]
    direction_x = middle_finger[0] - wrist[0]
    direction_y = middle_finger[1] - wrist[1]
    direction_length = math.hypot(direction_x, direction_y)

    if direction_length > 1e-6:
        xc += 0.5 * width * direction_x / direction_length
        yc += 0.5 * width * direction_y / direction_length

    theta = math.atan2(direction_y, direction_x) + math.pi / 2.0
    width *= 2.5
    height *= 2.5

    square = np.array(
        [[-1, -1, 1, 1], [-1, 1, -1, 1]],
        dtype=np.float32,
    )
    scales = np.array([width / 2.0, height / 2.0], dtype=np.float32)
    points = square * scales[:, None]

    cosine = math.cos(theta)
    sine = math.sin(theta)
    rotation = np.array([[cosine, -sine], [sine, cosine]], dtype=np.float32)
    points = rotation @ points
    points = points + np.array([[xc], [yc]], dtype=np.float32)
    return points.T


def crop_to_roi(frame, corners, size=256):
    destination = np.array(
        [[0, 0], [0, size - 1], [size - 1, 0]],
        dtype=np.float32,
    )
    affine = cv2.getAffineTransform(corners[:3].astype(np.float32), destination)
    cropped = cv2.warpAffine(
        frame,
        affine,
        (size, size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    rgb = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
    chw = np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0
    return np.expand_dims(chw, axis=0), affine


def detect_gesture(landmarks, handedness):
    finger_tips = [8, 12, 16, 20]
    fingers = []

    for tip in finger_tips:
        pip = tip - 2
        fingers.append(1 if landmarks[tip, 1] < landmarks[pip, 1] else 0)

    thumb_tip = landmarks[4]
    thumb_ip = landmarks[3]
    if handedness == "Right":
        fingers.append(1 if thumb_tip[0] > thumb_ip[0] else 0)
    else:
        fingers.append(1 if thumb_tip[0] < thumb_ip[0] else 0)

    total_fingers = sum(fingers)
    if total_fingers == 5:
        return "scroll_up"
    if total_fingers == 0:
        return "scroll_down"
    return "none"


def main():
    ensure_anchors()
    if not DETECTOR_PATH.exists() or not LANDMARK_PATH.exists():
        print("ONNX models are missing.")
        print("Run: python download_onnx.py")
        return

    detector = ort.InferenceSession(str(DETECTOR_PATH), providers=["CPUExecutionProvider"])
    landmark_detector = ort.InferenceSession(str(LANDMARK_PATH), providers=["CPUExecutionProvider"])
    anchors = np.load(ANCHORS_PATH).astype(np.float32).reshape(-1, 2, 2)

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    previous_time = 0.0
    last_scroll_time = 0.0

    print("Hand Gesture Scroll Control is running...")
    print("Show an open palm to scroll up.")
    print("Make a fist to scroll down.")
    print("Press 'q' to exit.")

    while True:
        success, frame = cap.read()
        if not success:
            print("Failed to grab frame.")
            break

        frame = cv2.flip(frame, 1)
        detector_input, scale, padding = resize_and_pad_rgb(frame)

        detector_outputs = detector.run(None, {"image": detector_input})
        box_coords = detector_outputs[0]
        box_scores = detector_outputs[1]
        detection = decode_detections(
            box_coords,
            box_scores,
            anchors,
            frame.shape,
            (scale, padding),
        )

        gesture = "none"
        handedness = "Unknown"

        if detection is not None:
            box, keypoints = detection
            cv2.rectangle(
                frame,
                (int(box[0]), int(box[1])),
                (int(box[2]), int(box[3])),
                (255, 0, 0),
                2,
            )

            roi = compute_hand_roi(box, keypoints)
            for start, end in ((0, 1), (1, 2), (2, 3), (3, 0)):
                cv2.line(
                    frame,
                    tuple(roi[start].astype(int)),
                    tuple(roi[end].astype(int)),
                    (0, 255, 0),
                    1,
                )

            landmark_input, affine = crop_to_roi(frame, roi)
            scores, lr, raw_landmarks = landmark_detector.run(
                None,
                {"image": landmark_input},
            )

            if float(scores[0]) >= 0.5:
                landmarks = raw_landmarks[0].copy()
                landmarks[:, :2] *= 256.0
                inverse_affine = cv2.invertAffineTransform(affine)
                homogeneous = np.column_stack((landmarks[:, :2], np.ones(21)))
                landmarks[:, :2] = homogeneous @ inverse_affine.T
                handedness = "Right" if float(lr[0]) >= 0.5 else "Left"
                gesture = detect_gesture(landmarks, handedness)

                for start, end in HAND_CONNECTIONS:
                    cv2.line(
                        frame,
                        tuple(np.rint(landmarks[start, :2]).astype(int)),
                        tuple(np.rint(landmarks[end, :2]).astype(int)),
                        (0, 255, 0),
                        2,
                    )
                for point in landmarks[:, :2]:
                    cv2.circle(
                        frame,
                        tuple(np.rint(point).astype(int)),
                        3,
                        (0, 0, 255),
                        -1,
                    )

                current_time = time.time()
                if gesture == "scroll_up" and current_time - last_scroll_time > SCROLL_DELAY:
                    pyautogui.scroll(SCROLL_SPEED)
                    last_scroll_time = current_time
                elif gesture == "scroll_down" and current_time - last_scroll_time > SCROLL_DELAY:
                    pyautogui.scroll(-SCROLL_SPEED)
                    last_scroll_time = current_time

        current_time = time.time()
        fps = 1.0 / (current_time - previous_time) if current_time - previous_time > 0 else 0.0
        previous_time = current_time

        cv2.putText(frame, f"Gesture: {gesture}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
        cv2.putText(frame, f"FPS: {int(fps)}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
        cv2.putText(frame, f"Hand: {handedness}", (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

        cv2.imshow("Hand Gesture Scroll Control - ONNX", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()