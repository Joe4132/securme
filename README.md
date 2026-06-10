# AI Security Camera System

A desktop security camera application with real-time object detection, human activity recognition, AI scene understanding, and suspicious activity alerts.

## Features

- **Live Camera Feed** - Real-time webcam display with start/stop controls and multi-camera support
- **Object Detection** - YOLOv8-powered detection of 80+ object classes (people, vehicles, phones, laptops, etc.)
- **Human Activity Recognition** - MediaPipe-based pose detection for standing, sitting, walking, running, falling, waving, raising hands
- **AI Scene Understanding** - Local vision-language model (via Ollama) for natural language scene descriptions
- **Suspicious Activity Detection** - Automated alerts for restricted area entry, long stays, running, fighting, falls, and unknown objects
- **AI Chat Panel** - Ask questions about the current scene in natural language
- **Evidence Capture** - Automatic screenshots with metadata for all security alerts
- **Object Tracking** - Persistent ID tracking across frames with velocity estimation

## System Requirements

- Windows 10/11 (or Linux/macOS)
- Python 3.9+
- Webcam
- 8GB+ RAM (16GB recommended)
- GPU recommended but not required

## Installation

### 1. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 2. Install Ollama (for AI features)

Download from: https://ollama.ai

After installation, pull a vision model:

```bash
ollama pull llava
```

Alternative lightweight models:
```bash
ollama pull moondream
```

The application will automatically detect available Ollama vision models.

### 3. Run the application

```bash
python app.py
```

## Usage

1. Select a camera from the dropdown (Camera 0 is usually the built-in webcam)
2. Click **Start** to begin camera capture
3. Objects will be detected and highlighted in real-time
4. The right panel shows detected objects, activities, and alerts
5. Use the **Analyze Scene** button or type questions in the AI chat panel
6. Click **Screenshot** to capture evidence manually
7. Browse captured evidence in the **Gallery**

## Project Structure

```
security-camera-ai/
├── app.py                   # Application entry point
├── camera.py                # Camera capture module
├── object_detection.py      # YOLOv8 object detection
├── activity_detection.py    # MediaPipe activity recognition
├── tracker.py               # IoU-based object tracking
├── ai_assistant.py          # Ollama vision-language integration
├── alerts.py                # Suspicious activity detection
├── gui.py                   # PyQt6 graphical interface
├── requirements.txt         # Python dependencies
├── README.md                # This file
├── screenshots/             # Captured evidence images
└── logs/                    # Alert log files
```

## Technical Details

- **Object Detection**: YOLOv8n via Ultralytics, detecting 80 COCO dataset classes
- **Activity Recognition**: MediaPipe Pose with angle-based classification
- **Object Tracking**: IoU-based tracker with velocity estimation
- **AI Scene Understanding**: Ollama REST API with local vision-language models
- **GUI Framework**: PyQt6 with custom dark theme
- **Camera**: OpenCV VideoCapture with threaded capture

## Configuration

- **Confidence threshold**: Adjust via slider in toolbar (default: 0.40)
- **Bounding boxes**: Toggle display via checkbox
- **Labels**: Toggle display via checkbox
- **Restricted zones**: Configure in code via `AlertManager.set_restricted_zones()`

## License

MIT
