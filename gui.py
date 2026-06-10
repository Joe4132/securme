import os
import glob
import json
import cv2
import numpy as np
from datetime import datetime
from collections import Counter

from PyQt6.QtCore import (
    Qt, QTimer, QSize, QThread, pyqtSignal, QRect
)
from PyQt6.QtGui import (
    QImage, QPixmap, QFont, QIcon, QColor, QPainter,
    QPalette, QAction, QKeySequence
)
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QComboBox, QTabWidget, QListWidget,
    QListWidgetItem, QTextEdit, QLineEdit, QGroupBox, QGridLayout,
    QSplitter, QScrollArea, QFrame, QToolBar, QStatusBar,
    QMessageBox, QDialog, QSlider, QFormLayout, QCheckBox,
    QMenu, QToolButton, QSizePolicy, QStackedWidget, QFileDialog
)

from camera import Camera, CameraWorker
from object_detection import DetectionWorker, ObjectDetector
from tracker import ObjectTracker
from ai_assistant import AIWorker


DARK_STYLE = """
QMainWindow {
    background-color: #1a1a2e;
}
QWidget {
    color: #e0e0e0;
    font-family: 'Segoe UI', 'Arial';
}
QLabel {
    color: #e0e0e0;
    background-color: transparent;
}
QPushButton {
    background-color: #16213e;
    color: #e0e0e0;
    border: 1px solid #0f3460;
    border-radius: 4px;
    padding: 8px 16px;
    font-size: 12px;
    font-weight: bold;
}
QPushButton:hover {
    background-color: #0f3460;
    border-color: #e94560;
}
QPushButton:pressed {
    background-color: #e94560;
}
QPushButton:disabled {
    background-color: #2a2a3e;
    color: #666;
    border-color: #333;
}
QComboBox {
    background-color: #16213e;
    color: #e0e0e0;
    border: 1px solid #0f3460;
    border-radius: 4px;
    padding: 6px 12px;
    font-size: 12px;
}
QComboBox:hover {
    border-color: #e94560;
}
QComboBox::drop-down {
    border: none;
}
QComboBox::down-arrow {
    image: none;
    border-left: 5px solid transparent;
    border-right: 5px solid transparent;
    border-top: 5px solid #e0e0e0;
    margin-right: 8px;
}
QComboBox QAbstractItemView {
    background-color: #16213e;
    color: #e0e0e0;
    selection-background-color: #0f3460;
    border: 1px solid #0f3460;
}
QTabWidget::pane {
    background-color: #1a1a2e;
    border: 1px solid #0f3460;
    border-top: none;
}
QTabBar::tab {
    background-color: #16213e;
    color: #888;
    padding: 8px 16px;
    border: 1px solid #0f3460;
    border-bottom: none;
    border-top-left-radius: 4px;
    border-top-right-radius: 4px;
    font-weight: bold;
}
QTabBar::tab:selected {
    background-color: #1a1a2e;
    color: #e94560;
    border-bottom: 2px solid #e94560;
}
QTabBar::tab:hover {
    color: #e0e0e0;
}
QListWidget {
    background-color: #16213e;
    border: 1px solid #0f3460;
    border-radius: 4px;
    padding: 4px;
    font-size: 12px;
}
QListWidget::item {
    padding: 6px;
    border-bottom: 1px solid #0f3460;
}
QListWidget::item:hover {
    background-color: #0f3460;
}
QListWidget::item:selected {
    background-color: #e94560;
    color: white;
}
QTextEdit {
    background-color: #16213e;
    border: 1px solid #0f3460;
    border-radius: 4px;
    padding: 8px;
    font-size: 12px;
    color: #e0e0e0;
}
QLineEdit {
    background-color: #16213e;
    border: 1px solid #0f3460;
    border-radius: 4px;
    padding: 8px;
    font-size: 12px;
    color: #e0e0e0;
}
QLineEdit:focus {
    border-color: #e94560;
}
QGroupBox {
    font-weight: bold;
    border: 1px solid #0f3460;
    border-radius: 4px;
    margin-top: 8px;
    padding-top: 12px;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 5px;
    color: #e94560;
}
QScrollBar:vertical {
    background-color: #16213e;
    width: 10px;
    border-radius: 5px;
}
QScrollBar::handle:vertical {
    background-color: #0f3460;
    border-radius: 5px;
    min-height: 30px;
}
QScrollBar::handle:vertical:hover {
    background-color: #e94560;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}
QStatusBar {
    background-color: #16213e;
    color: #888;
    border-top: 1px solid #0f3460;
}
QToolBar {
    background-color: #16213e;
    border-bottom: 1px solid #0f3460;
    padding: 4px;
    spacing: 8px;
}
QSlider::groove:horizontal {
    height: 6px;
    background: #16213e;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #e94560;
    width: 14px;
    height: 14px;
    margin: -4px 0;
    border-radius: 7px;
}
QSlider::sub-page:horizontal {
    background: #e94560;
    border-radius: 3px;
}
QCheckBox {
    spacing: 8px;
}
QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border: 2px solid #0f3460;
    border-radius: 3px;
    background-color: #16213e;
}
QCheckBox::indicator:checked {
    background-color: #e94560;
    border-color: #e94560;
}
"""


class CameraFeedWidget(QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(640, 480)
        self.setStyleSheet("background-color: #0a0a1a; border: 2px solid #0f3460; border-radius: 8px;")
        self.setText("Camera Off\n\nPress Start to begin")
        self.setFont(QFont("Segoe UI", 16))
        self._pixmap = None

    def set_frame(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        bytes_per_line = ch * w
        qt_img = QImage(rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
        scaled = qt_img.scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio,
                               Qt.TransformationMode.SmoothTransformation)
        self._pixmap = QPixmap.fromImage(scaled)
        self.setPixmap(self._pixmap)




class GalleryDialog(QDialog):
    def __init__(self, screenshots_dir, parent=None):
        super().__init__(parent)
        self.screenshots_dir = screenshots_dir
        self.setWindowTitle("Evidence Gallery")
        self.setMinimumSize(900, 600)
        self.setStyleSheet(DARK_STYLE)
        self.setup_ui()
        self.load_images()

    def setup_ui(self):
        layout = QVBoxLayout(self)

        toolbar = QHBoxLayout()
        self.refresh_btn = QPushButton("Refresh")
        self.refresh_btn.clicked.connect(self.load_images)
        self.delete_btn = QPushButton("Delete Selected")
        self.delete_btn.clicked.connect(self.delete_selected)
        toolbar.addWidget(self.refresh_btn)
        toolbar.addWidget(self.delete_btn)
        toolbar.addStretch()
        layout.addLayout(toolbar)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        self.gallery_widget = QWidget()
        self.gallery_layout = QGridLayout(self.gallery_widget)
        self.gallery_layout.setSpacing(10)
        scroll.setWidget(self.gallery_widget)
        layout.addWidget(scroll)

        self.info_label = QLabel("Click an image for details")
        self.info_label.setStyleSheet("padding: 8px;")
        layout.addWidget(self.info_label)

    def load_images(self):
        while self.gallery_layout.count():
            item = self.gallery_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        files = sorted(
            (f for f in glob.glob(os.path.join(self.screenshots_dir, "*.jpg")) if os.path.exists(f)),
            key=lambda f: os.path.getmtime(f) if os.path.exists(f) else 0,
            reverse=True
        )

        if not files:
            label = QLabel("No evidence images captured yet.")
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label.setStyleSheet("color: #888; font-size: 14px; padding: 40px;")
            self.gallery_layout.addWidget(label, 0, 0)
            return

        row = col = 0
        for filepath in files[:50]:
            frame = QFrame()
            frame.setStyleSheet("QFrame { background-color: #16213e; border: 1px solid #0f3460; border-radius: 4px; padding: 4px; }")
            fl = QVBoxLayout(frame)
            fl.setContentsMargins(4, 4, 4, 4)

            pixmap = QPixmap(filepath)
            if not pixmap.isNull():
                lbl = QLabel()
                lbl.setPixmap(pixmap.scaled(200, 150, Qt.AspectRatioMode.KeepAspectRatio,
                                            Qt.TransformationMode.SmoothTransformation))
                lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
                fl.addWidget(lbl)

            basename = os.path.basename(filepath)
            name_lbl = QLabel(basename[:30])
            name_lbl.setStyleSheet("color: #888; font-size: 10px; text-align: center;")
            name_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            fl.addWidget(name_lbl)

            frame.mousePressEvent = lambda e, fp=filepath, fn=basename: self.show_image_info(fp, fn)
            lbl.mousePressEvent = lambda e, fp=filepath, fn=basename: self.show_image_info(fp, fn)
            name_lbl.mousePressEvent = lambda e, fp=filepath, fn=basename: self.show_image_info(fp, fn)

            self.gallery_layout.addWidget(frame, row, col)
            col += 1
            if col >= 4:
                col = 0
                row += 1

    def show_image_info(self, filepath, basename):
        meta_path = filepath.replace('.jpg', '.json')
        info = f"File: {basename}\n"
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                meta = json.load(f)
            info += f"Type: {meta.get('type', 'N/A')}\n"
            info += f"Time: {meta.get('timestamp', 'N/A')}\n"
            info += f"Info: {meta.get('info', 'N/A')}"
        self.info_label.setText(info)

    def delete_selected(self):
        QMessageBox.information(self, "Delete",
                                "Select images from the gallery folder manually.\n"
                                f"Location: {self.screenshots_dir}")


class SecurityCameraGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AI Security Camera System")
        self.setMinimumSize(1280, 800)
        self.setStyleSheet(DARK_STYLE)

        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.screenshots_dir = os.path.join(base_dir, 'screenshots')
        self.logs_dir = os.path.join(base_dir, 'logs')
        os.makedirs(self.screenshots_dir, exist_ok=True)
        os.makedirs(self.logs_dir, exist_ok=True)

        self._current_frame = None
        self._detections = []
        self._tracked_objects = []
        self._camera_running = False
        self._frame_count = 0
        self._show_boxes = True
        self._show_labels = True

        self._camera_worker = None
        self._detection_worker = None
        self._ai_worker = None
        self._tracker = ObjectTracker()

        self._prev_commentary = ""
        self._commentary_timer = QTimer(self)
        self._commentary_timer.setInterval(20000)
        self._commentary_timer.timeout.connect(self._request_ai_commentary)

        self._commentary_log = os.path.join(self.logs_dir, 'commentary.jsonl')
        self._cleanup_timer = QTimer(self)
        self._cleanup_timer.setInterval(3600000)
        self._cleanup_timer.timeout.connect(self._cleanup_old_logs)
        self._cleanup_timer.start()

        self.setup_ui()
        self.setup_timers()
        QTimer.singleShot(500, self._check_ai_status)

    def _check_ai_status(self):
        provider, model = self._get_ai_provider_and_model()
        if provider == 'openai':
            from ai_assistant import OPENAI_API_KEY
            if OPENAI_API_KEY:
                self.ai_status_label.setText(f"AI: \u2705 {model}")
                self.ai_status_label.setStyleSheet("color: #4ecdc4; font-weight: bold; font-size: 11px;")
            else:
                self.ai_status_label.setText("AI: \u274c no OPENAI_API_KEY set")
                self.ai_status_label.setStyleSheet("color: #e94560; font-weight: bold; font-size: 11px;")
        else:
            try:
                import requests
                r = requests.get("http://localhost:11434/api/tags", timeout=2)
                if r.status_code == 200:
                    models = r.json().get('models', [])
                    vision_models = [m['name'] for m in models if any(
                        v in m['name'].lower() for v in ('llava', 'moondream', 'bakllava', 'cogvlm', 'qwen', 'vision')
                    )]
                    if vision_models:
                        self.ai_status_label.setText(f"AI: \u2705 {vision_models[0]}")
                        self.ai_status_label.setStyleSheet("color: #4ecdc4; font-weight: bold; font-size: 11px;")
                    elif models:
                        self.ai_status_label.setText(f"AI: \u26a0\ufe0f no vision model")
                        self.ai_status_label.setStyleSheet("color: #ffd700; font-weight: bold; font-size: 11px;")
                    else:
                        self.ai_status_label.setText("AI: \u274c no models (ollama pull llava)")
                        self.ai_status_label.setStyleSheet("color: #e94560; font-weight: bold; font-size: 11px;")
                else:
                    self.ai_status_label.setText("AI: \u274c Ollama not running")
                    self.ai_status_label.setStyleSheet("color: #e94560; font-weight: bold; font-size: 11px;")
            except Exception:
                self.ai_status_label.setText("AI: \u274c Ollama not found")
                self.ai_status_label.setStyleSheet("color: #e94560; font-weight: bold; font-size: 11px;")

    def setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(8, 4, 8, 8)
        main_layout.setSpacing(6)

        self.setup_toolbar()

        splitter = QSplitter(Qt.Orientation.Horizontal)

        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 4, 0)

        self.camera_feed = CameraFeedWidget()
        left_layout.addWidget(self.camera_feed, 1)

        info_layout = QHBoxLayout()
        self.fps_label = QLabel("FPS: 0")
        self.fps_label.setStyleSheet("color: #4ecdc4; font-weight: bold;")
        self.object_count_label = QLabel("Objects: 0")
        self.object_count_label.setStyleSheet("color: #ffd700;")
        self.person_count_label = QLabel("People: 0")
        self.person_count_label.setStyleSheet("color: #e94560; font-weight: bold;")
        info_layout.addWidget(self.fps_label)
        info_layout.addWidget(self.object_count_label)
        info_layout.addWidget(self.person_count_label)
        info_layout.addStretch()
        left_layout.addLayout(info_layout)

        splitter.addWidget(left_panel)

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(4, 0, 0, 0)
        right_layout.setSpacing(4)

        self.right_tabs = QTabWidget()
        self.right_tabs.setTabPosition(QTabWidget.TabPosition.North)

        self._objects_tab = QWidget()
        objects_layout = QVBoxLayout(self._objects_tab)
        objects_layout.setContentsMargins(4, 4, 4, 4)
        self.object_list = QListWidget()
        objects_layout.addWidget(QLabel("Detected Objects:"))
        objects_layout.addWidget(self.object_list)
        self.right_tabs.addTab(self._objects_tab, "Objects")

        self._commentary_tab = QWidget()
        commentary_layout = QVBoxLayout(self._commentary_tab)
        commentary_layout.setContentsMargins(4, 4, 4, 4)
        self.commentary_display = QTextEdit()
        self.commentary_display.setReadOnly(True)
        self.commentary_display.setPlaceholderText("Detailed AI commentary will appear here every 20 seconds...")
        commentary_layout.addWidget(QLabel("AI Scene Description:"))
        commentary_layout.addWidget(self.commentary_display)

        self.right_tabs.addTab(self._commentary_tab, "Commentary")

        right_layout.addWidget(self.right_tabs, 1)
        splitter.addWidget(right_panel)

        splitter.setSizes([700, 300])
        main_layout.addWidget(splitter, 1)

        self._update_status("Ready. Select a camera and press Start.")

    def setup_toolbar(self):
        toolbar = QToolBar("Camera Controls")
        toolbar.setIconSize(QSize(16, 16))
        toolbar.setMovable(False)
        self.addToolBar(toolbar)

        self.camera_combo = QComboBox()
        self.camera_combo.setMinimumWidth(150)
        self.refresh_cameras()
        toolbar.addWidget(QLabel(" Camera:"))
        toolbar.addWidget(self.camera_combo)

        toolbar.addSeparator()

        self.start_btn = QPushButton("Start")
        self.start_btn.setFixedWidth(80)
        self.start_btn.clicked.connect(self.toggle_camera)
        toolbar.addWidget(self.start_btn)

        self.screenshot_btn = QPushButton("Screenshot")
        self.screenshot_btn.setFixedWidth(100)
        self.screenshot_btn.clicked.connect(self.take_screenshot)
        self.screenshot_btn.setEnabled(False)
        toolbar.addWidget(self.screenshot_btn)

        self.gallery_btn = QPushButton("Gallery")
        self.gallery_btn.setFixedWidth(80)
        self.gallery_btn.clicked.connect(self.open_gallery)
        toolbar.addWidget(self.gallery_btn)

        toolbar.addSeparator()

        self.show_boxes_cb = QCheckBox("Bounding Boxes")
        self.show_boxes_cb.setChecked(True)
        self.show_boxes_cb.stateChanged.connect(
            lambda s: setattr(self, '_show_boxes', s == Qt.CheckState.Checked.value)
        )
        toolbar.addWidget(self.show_boxes_cb)

        self.show_labels_cb = QCheckBox("Labels")
        self.show_labels_cb.setChecked(True)
        self.show_labels_cb.stateChanged.connect(
            lambda s: setattr(self, '_show_labels', s == Qt.CheckState.Checked.value)
        )
        toolbar.addWidget(self.show_labels_cb)

        toolbar.addSeparator()

        self.confidence_slider = QSlider(Qt.Orientation.Horizontal)
        self.confidence_slider.setRange(10, 90)
        self.confidence_slider.setValue(40)
        self.confidence_slider.setFixedWidth(120)
        self.confidence_slider.valueChanged.connect(self.on_confidence_changed)
        toolbar.addWidget(QLabel(" Confidence:"))
        toolbar.addWidget(self.confidence_slider)
        self.conf_label = QLabel("0.40")
        self.conf_label.setStyleSheet("color: #4ecdc4; font-weight: bold;")
        toolbar.addWidget(self.conf_label)

        toolbar.addSeparator()

        self.ai_status_label = QLabel("AI: \u26a0\ufe0f checking...")
        self.ai_status_label.setStyleSheet("color: #ffd700; font-weight: bold; font-size: 11px;")
        toolbar.addWidget(self.ai_status_label)

        toolbar.addSeparator()

        self.ai_model_label = QLabel("AI: GPT")
        self.ai_model_label.setStyleSheet("color: #e94560; font-weight: bold; font-size: 11px; padding: 0 8px;")
        toolbar.addWidget(self.ai_model_label)

        self.gpt_btn = QPushButton("GPT")
        self.gpt_btn.setCheckable(True)
        self.gpt_btn.setChecked(True)
        self.gpt_btn.setFixedWidth(70)
        self.gpt_btn.setStyleSheet("QPushButton:checked { background-color: #0f3460; border: 2px solid #e94560; }")
        self.gpt_btn.clicked.connect(lambda: self._set_ai_model("openai:gpt-4o"))
        toolbar.addWidget(self.gpt_btn)

        self.llava_btn = QPushButton("LLaVA")
        self.llava_btn.setCheckable(True)
        self.llava_btn.setFixedWidth(70)
        self.llava_btn.setStyleSheet("QPushButton:checked { background-color: #0f3460; border: 2px solid #4ecdc4; }")
        self.llava_btn.clicked.connect(lambda: self._set_ai_model("ollama:llava"))
        toolbar.addWidget(self.llava_btn)

        self.qwen3_btn = QPushButton("Qwen3")
        self.qwen3_btn.setCheckable(True)
        self.qwen3_btn.setFixedWidth(70)
        self.qwen3_btn.setStyleSheet("QPushButton:checked { background-color: #0f3460; border: 2px solid #a855f7; }")
        self.qwen3_btn.clicked.connect(lambda: self._set_ai_model("ollama:qwen3"))
        toolbar.addWidget(self.qwen3_btn)

    def refresh_cameras(self):
        self.camera_combo.clear()
        devices = Camera.get_device_list() if hasattr(Camera, 'get_device_list') else []
        if not devices:
            devices = [0]
        for d in devices:
            self.camera_combo.addItem(f"Camera {d}", d)

    def setup_timers(self):
        self._fps_timer = QTimer()
        self._fps_timer.setInterval(1000)
        self._fps_timer.timeout.connect(self._update_fps)
        self._fps_counter = 0
        self._fps_value = 0
        self._fps_timer.start()

    def toggle_camera(self):
        if self._camera_running:
            self.stop_camera()
        else:
            self.start_camera()

    def _get_ai_provider_and_model(self):
        if self.llava_btn.isChecked():
            return "ollama", "llava"
        if self.qwen3_btn.isChecked():
            return "ollama", "qwen3"
        return "openai", "gpt-4o"

    def _set_ai_model(self, val):
        provider, _, model = val.partition(':')
        self.llava_btn.setChecked(val == "ollama:llava")
        self.qwen3_btn.setChecked(val == "ollama:qwen3")
        self.gpt_btn.setChecked(provider == "openai")
        if val == "ollama:llava":
            label = "LLaVA"
            color = "#4ecdc4"
        elif val == "ollama:qwen3":
            label = "Qwen3"
            color = "#a855f7"
        else:
            label = "GPT"
            color = "#e94560"
        self.ai_model_label.setText(f"AI: {label}")
        self.ai_model_label.setStyleSheet(f"color: {color}; font-weight: bold; font-size: 11px; padding: 0 8px;")
        self._check_ai_status()

    def start_camera(self):
        camera_id = self.camera_combo.currentData()
        if camera_id is None:
            camera_id = 0

        self._camera_worker = CameraWorker(camera_id)
        self._camera_worker.frame_captured.connect(self.on_frame)
        self._camera_worker.camera_error.connect(self.on_camera_error)
        self._camera_worker.camera_started.connect(self.on_camera_started)
        self._camera_worker.start()

        self._update_status("Loading YOLO model...")
        QApplication.processEvents()
        try:
            detector = ObjectDetector(confidence=self.confidence_slider.value() / 100.0)
            self._detection_worker = DetectionWorker(detector=detector)
        except Exception as e:
            self._update_status(f"YOLO load failed, will retry in thread: {e}")
            self._detection_worker = DetectionWorker(confidence=self.confidence_slider.value() / 100.0)

        self._detection_worker.detection_ready.connect(self.on_detection_result)
        self._detection_worker.detection_error.connect(lambda e: self._update_status(f"Detection error: {e}"))
        self._detection_worker.start()

        provider, model = self._get_ai_provider_and_model()
        self._start_ai_worker(provider, model)
        self._tracker = ObjectTracker()
        self._prev_commentary = ""
        self.commentary_display.clear()
        self._commentary_timer.start()
        QTimer.singleShot(3000, self._request_ai_commentary)

        self._camera_running = True
        self.start_btn.setText("Stop")
        self.start_btn.setStyleSheet("background-color: #e94560;")
        self.screenshot_btn.setEnabled(True)
        self._update_status(f"Camera {camera_id} started")

    def stop_camera(self):
        if self._camera_worker:
            self._camera_worker.stop()
        if self._detection_worker:
            self._detection_worker.stop()
        if self._ai_worker:
            self._ai_worker.stop()

        self._commentary_timer.stop()
        self._camera_worker = None
        self._detection_worker = None
        self._ai_worker = None
        self._current_frame = None
        self._tracked_objects = []
        self._detections = []
        self._camera_running = False

        self.start_btn.setText("Start")
        self.start_btn.setStyleSheet("")
        self.screenshot_btn.setEnabled(False)
        self.camera_feed.setText("Camera Off\n\nPress Start to begin")
        self.camera_feed.setPixmap(QPixmap())
        self.object_list.clear()
        self._update_status("Camera stopped")

    def on_frame(self, frame):
        self._current_frame = frame
        self._frame_count += 1
        self._fps_counter += 1

        display = frame.copy()

        if self._detection_worker:
            self._detection_worker.submit_frame(frame)

        if self._show_boxes and self._detections:
            display = ObjectDetector.draw_detections(display, self._detections, True, self._show_labels)

        self.camera_feed.set_frame(display)

        if self._frame_count % 5 == 0:
            self._update_ui_info()

    def on_detection_result(self, result):
        frame, detections = result
        self._detections = detections
        self._tracked_objects = self._tracker.update(detections)

    def on_camera_error(self, error_msg):
        self._update_status(f"Camera error: {error_msg}")
        if self._camera_running:
            self.stop_camera()

    def on_camera_started(self):
        self._update_status("Camera started successfully")

    def _request_ai_commentary(self):
        try:
            if self._current_frame is None or not self._ai_worker:
                return
            if not self._ai_worker.isRunning():
                self._start_ai_worker(*self._get_ai_provider_and_model())
                QTimer.singleShot(2000, self._request_ai_commentary)
                return
            self._update_status("AI: analyzing scene...")
            context = self._build_detection_context(self._current_frame)
            self._ai_worker.request_analysis(
                self._current_frame, context, self._prev_commentary
            )
        except Exception as e:
            self._update_status(f"AI commentary error: {e}")

    def _start_ai_worker(self, provider='ollama', model='llava'):
        if self._ai_worker:
            self._ai_worker.stop()
        self._ai_worker = AIWorker(provider=provider, model=model)
        self._ai_worker.analysis_ready.connect(self.on_ai_analysis)
        self._ai_worker.worker_error.connect(self._on_ai_worker_error)
        self._ai_worker.start()

    def _on_ai_worker_error(self, error):
        self._update_status(f"AI error: {error}")

    def on_ai_analysis(self, response):
        if response == self._prev_commentary:
            self._update_status("AI commentary unchanged")
            return
        provider, model = self._get_ai_provider_and_model()
        now = datetime.now()
        ts = now.strftime('%H:%M:%S')
        tag = "GPT" if provider == "openai" else "LLaVA"
        line = f"[{ts}] [{tag}] {response}"
        self.commentary_display.append(line)
        self._prev_commentary = response
        self.right_tabs.setCurrentIndex(1)
        self._update_status(f"AI commentary updated ({tag})")
        self._log_commentary(now.isoformat(), response)

    def _log_commentary(self, timestamp, text):
        try:
            with open(self._commentary_log, 'a', encoding='utf-8') as f:
                f.write(json.dumps({'timestamp': timestamp, 'text': text}) + '\n')
        except Exception:
            pass

    def _cleanup_old_logs(self):
        cutoff = datetime.now().timestamp() - 86400
        for fname in ('commentary.jsonl',):
            path = os.path.join(self.logs_dir, fname)
            if not os.path.exists(path):
                continue
            try:
                lines = []
                with open(path, 'r', encoding='utf-8') as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            entry = json.loads(line)
                            ts = entry.get('timestamp', '')
                            if ts:
                                entry_time = datetime.fromisoformat(ts).timestamp()
                                if entry_time >= cutoff:
                                    lines.append(line)
                            else:
                                lines.append(line)
                        except Exception:
                            lines.append(line)
                with open(path, 'w', encoding='utf-8') as f:
                    f.write('\n'.join(lines) + '\n')
            except Exception:
                pass

    def _build_detection_context(self, frame=None):
        h, w = frame.shape[:2] if frame is not None else (720, 1280)
        context = {
            'objects': Counter(d['class_name'] for d in self._detections) if self._detections else {},
            'total_objects': len(self._detections) if self._detections else 0,
            'people': sum(1 for d in self._detections if d['class_name'] == 'person') if self._detections else 0,
            'tracked_objects': self._tracked_objects if self._tracked_objects else [],
            'frame_width': w,
            'frame_height': h
        }
        return context

    def take_screenshot(self):
        if self._current_frame is None:
            return
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"screenshot_{timestamp}.jpg"
        filepath = os.path.join(self.screenshots_dir, filename)
        cv2.imwrite(filepath, self._current_frame)
        meta = {
            'timestamp': datetime.now().isoformat(),
            'type': 'manual_screenshot',
            'detections': len(self._detections),
            'people': sum(1 for d in self._detections if d['class_name'] == 'person')
        }
        with open(filepath.replace('.jpg', '.json'), 'w') as f:
            json.dump(meta, f, indent=2)
        self._update_status(f"Screenshot saved: {filename}")

    def open_gallery(self):
        dialog = GalleryDialog(self.screenshots_dir, self)
        dialog.exec()

    def on_confidence_changed(self, value):
        conf = value / 100.0
        self.conf_label.setText(f"{conf:.2f}")
        if self._detection_worker and self._detection_worker.isRunning():
            self._detection_worker.update_confidence(conf)

    def _update_fps(self):
        self._fps_value = self._fps_counter
        self._fps_counter = 0
        self.fps_label.setText(f"FPS: {self._fps_value}")

    def _update_ui_info(self):
        self.object_list.clear()
        obj_counts = Counter(d['class_name'] for d in self._detections)
        for obj_name, count in obj_counts.most_common():
            item = QListWidgetItem(f"  {obj_name}: {count}")
            if obj_name == 'person':
                item.setForeground(QColor('#e94560'))
            elif count > 1:
                item.setForeground(QColor('#ffd700'))
            self.object_list.addItem(item)

        self.object_count_label.setText(f"Objects: {len(self._detections)}")
        self.person_count_label.setText(f"People: {obj_counts.get('person', 0)}")

    def _update_status(self, message):
        self.statusBar().showMessage(message)

    def closeEvent(self, event):
        self.stop_camera()
        event.accept()
