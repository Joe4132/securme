import os
import cv2
import numpy as np
from pathlib import Path
from PyQt6.QtCore import QThread, pyqtSignal


def _patch_ultralytics_git():
    _orig_exists = Path.exists
    def _safe_exists(self):
        try:
            return _orig_exists(self)
        except OSError:
            return False
    Path.exists = _safe_exists


_patch_ultralytics_git()

COCO_CLASSES = {
    0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 4: 'airplane',
    5: 'bus', 6: 'train', 7: 'truck', 8: 'boat', 9: 'traffic light',
    10: 'fire hydrant', 11: 'stop sign', 12: 'parking meter', 13: 'bench',
    14: 'bird', 15: 'cat', 16: 'dog', 17: 'horse', 18: 'sheep', 19: 'cow',
    20: 'elephant', 21: 'bear', 22: 'zebra', 23: 'giraffe', 24: 'backpack',
    25: 'umbrella', 26: 'handbag', 27: 'tie', 28: 'suitcase', 29: 'frisbee',
    30: 'skis', 31: 'snowboard', 32: 'sports ball', 33: 'kite',
    34: 'baseball bat', 35: 'baseball glove', 36: 'skateboard',
    37: 'surfboard', 38: 'tennis racket', 39: 'bottle', 40: 'wine glass',
    41: 'cup', 42: 'fork', 43: 'knife', 44: 'spoon', 45: 'bowl',
    46: 'banana', 47: 'apple', 48: 'sandwich', 49: 'orange', 50: 'broccoli',
    51: 'carrot', 52: 'hot dog', 53: 'pizza', 54: 'donut', 55: 'cake',
    56: 'chair', 57: 'couch', 58: 'potted plant', 59: 'bed',
    60: 'dining table', 61: 'toilet', 62: 'tv', 63: 'laptop', 64: 'mouse',
    65: 'remote', 66: 'keyboard', 67: 'cell phone', 68: 'microwave',
    69: 'oven', 70: 'toaster', 71: 'sink', 72: 'refrigerator', 73: 'book',
    74: 'clock', 75: 'vase', 76: 'scissors', 77: 'teddy bear',
    78: 'hair drier', 79: 'toothbrush'
}

PRIORITY_CLASSES = {0: 'person', 2: 'car', 1: 'bicycle', 67: 'cell phone',
                    63: 'laptop', 24: 'backpack', 16: 'dog', 15: 'cat',
                    28: 'suitcase', 26: 'handbag'}


class ObjectDetector:
    def __init__(self, model_path='yolov8n.pt', confidence=0.4):
        self.model_path = model_path
        self.confidence = confidence
        self.model = None
        self._load_model()

    def _load_model(self):
        try:
            from ultralytics import YOLO
            self.model = YOLO(self.model_path)
        except Exception as e:
            raise RuntimeError(f"Failed to load YOLO model: {e}")

    def detect(self, frame):
        if self.model is None:
            return []

        results = self.model(frame, conf=self.confidence, verbose=False, device='cpu')
        if not results:
            return []

        detections = []
        boxes = results[0].boxes
        if boxes is None:
            return []

        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = box.conf[0].item()
            cls = int(box.cls[0].item())
            detections.append({
                'bbox': [float(x1), float(y1), float(x2), float(y2)],
                'confidence': conf,
                'class_id': cls,
                'class_name': COCO_CLASSES.get(cls, f'class_{cls}')
            })
        return detections

    @staticmethod
    def draw_detections(frame, detections, show_boxes=True, show_labels=True):
        if not show_boxes:
            return frame

        display = frame.copy()
        for det in detections:
            x1, y1, x2, y2 = map(int, det['bbox'])
            is_person = det['class_name'] == 'person'
            color = (0, 255, 0) if is_person else (255, 191, 0)

            cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)

            if show_labels:
                track_id = det.get('track_id', '')
                label = det['class_name']
                if track_id != '':
                    label = f"#{track_id} {label}"
                label += f" {det['confidence']:.2f}"

                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
                cv2.rectangle(display, (x1, y1 - th - 10), (x1 + tw + 10, y1), color, -1)
                cv2.putText(display, label, (x1 + 5, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)

        return display


class DetectionWorker(QThread):
    detection_ready = pyqtSignal(object)
    detection_error = pyqtSignal(str)

    def __init__(self, detector=None, confidence=0.4, parent=None):
        super().__init__(parent)
        self.confidence = confidence
        self._detector = detector
        self._pending_frame = None
        self._running = False
        self._skip_counter = 0
        self._process_every = 2

    def run(self):
        if self._detector is None:
            try:
                self._detector = ObjectDetector(confidence=self.confidence)
            except Exception as e:
                self.detection_error.emit(f"YOLO model loading failed: {e}")
                return

        self._running = True
        while self._running:
            if self._pending_frame is not None:
                self._skip_counter += 1
                if self._skip_counter % self._process_every == 0:
                    frame = self._pending_frame
                    self._pending_frame = None
                    try:
                        detections = self._detector.detect(frame)
                        self.detection_ready.emit((frame, detections))
                    except Exception as e:
                        self.detection_error.emit(str(e))
            else:
                self.msleep(10)

    def submit_frame(self, frame):
        self._pending_frame = frame

    def stop(self):
        self._running = False
        self.wait(2000)

    def update_confidence(self, confidence):
        self.confidence = confidence
        if self._detector is not None:
            self._detector.confidence = confidence
