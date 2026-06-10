import cv2
import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal


class Camera:
    def __init__(self, camera_id=0):
        self.camera_id = camera_id
        self.cap = None

    def open(self):
        self.cap = cv2.VideoCapture(self.camera_id)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return self.cap.isOpened()

    def read(self):
        if self.cap is None:
            return False, None
        return self.cap.read()

    def release(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    @staticmethod
    def get_device_list():
        available = []
        for i in range(10):
            try:
                cap = cv2.VideoCapture(i)
                if cap.isOpened():
                    available.append(i)
                    cap.release()
            except Exception:
                pass
        return available


class CameraWorker(QThread):
    frame_captured = pyqtSignal(object)
    camera_error = pyqtSignal(str)
    camera_started = pyqtSignal()

    def __init__(self, camera_id=0, parent=None):
        super().__init__(parent)
        self.camera_id = camera_id
        self._running = False
        self._camera = None

    def run(self):
        self._camera = Camera(self.camera_id)
        if not self._camera.open():
            self.camera_error.emit(f"Cannot open camera {self.camera_id}")
            return

        self._running = True
        self.camera_started.emit()

        while self._running:
            ret, frame = self._camera.read()
            if ret:
                self.frame_captured.emit(frame)
            else:
                self.camera_error.emit("Failed to read frame from camera")
                break

        self._camera.release()

    def stop(self):
        self._running = False
        self.wait(2000)

    def switch_camera(self, camera_id):
        self.camera_id = camera_id
        if self._running:
            self.stop()
            self.start()
