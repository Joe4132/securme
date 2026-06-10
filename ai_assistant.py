import os
import json
import base64
import cv2
import numpy as np
import requests
from PyQt6.QtCore import QThread, pyqtSignal


OLLAMA_API_URL = "http://localhost:11434/api"
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
OPENAI_DEFAULT_MODEL = "gpt-4o"


class AIAssistant:
    def __init__(self, model='llava', base_url=OLLAMA_API_URL):
        self.model = model
        self.base_url = base_url
        self._available = False
        self._check_availability()

    def _check_availability(self):
        try:
            response = requests.get(f"{self.base_url}/tags", timeout=3)
            if response.status_code == 200:
                models = response.json().get('models', [])
                self._available = any(m['name'].startswith(self.model) for m in models)
                if not self._available:
                    available = [m['name'] for m in models]
                    if available:
                        vision_models = [m for m in available if any(v in m.lower()
                                        for v in ('llava', 'moondream', 'bakllava', 'cogvlm', 'qwen', 'vision'))]
                        if vision_models:
                            self.model = vision_models[0]
                            self._available = True
            else:
                self._available = False
        except requests.exceptions.ConnectionError:
            self._available = False
        except Exception:
            self._available = False

    @property
    def available(self):
        return self._available

    @staticmethod
    def _fallback_commentary(detection_context):
        if not detection_context:
            return "Scene observed — no objects detected."
        objs = detection_context.get('objects', {})
        people = detection_context.get('people', 0)
        tracked = detection_context.get('tracked_objects', [])
        fw = detection_context.get('frame_width', 1280)

        parts = []
        person_parts = []
        for t in tracked:
            if t['class_name'] != 'person':
                continue
            x1, y1, x2, y2 = t['bbox']
            cx = (x1 + x2) / 2
            cx_norm = cx / fw if fw > 0 else 0.5
            position = 'center'
            if cx_norm < 0.33:
                position = 'left side'
            elif cx_norm > 0.67:
                position = 'right side'
            person_parts.append(f"Person #{t['track_id']} on the {position}")

        if person_parts:
            parts.append('; '.join(person_parts))
        elif people:
            parts.append(f"{people} person{'s' if people > 1 else ''}")

        other = {}
        for t in tracked:
            if t['class_name'] == 'person':
                continue
            name = t['class_name']
            x1, y1, x2, y2 = t['bbox']
            cx = (x1 + x2) / 2
            cx_norm = cx / fw if fw > 0 else 0.5
            position = 'center'
            if cx_norm < 0.33:
                position = 'left'
            elif cx_norm > 0.67:
                position = 'right'
            if name not in other:
                other[name] = []
            other[name].append(position)

        other_items = []
        for name, positions in sorted(other.items(), key=lambda x: -len(x[1]))[:3]:
            count = len(positions)
            pos = positions[0]
            if count == 1:
                other_items.append(f"a {name} on the {pos}")
            else:
                other_items.append(f"{count} {name}s on the {pos}")
        if other_items:
            parts.append(', '.join(other_items))

        return " | ".join(parts) if parts else "Scene observed — no objects detected."

    @staticmethod
    def _encode_frame(frame):
        h, w = frame.shape[:2]
        if w > 640:
            scale = 640 / w
            new_w, new_h = 640, int(h * scale)
            frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
        _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
        return base64.b64encode(buffer).decode('utf-8')

    def analyze_scene(self, frame, detection_context=None, previous_commentary=None):
        if not self._available:
            return self._fallback_commentary(detection_context)

        img_b64 = self._encode_frame(frame)

        context = ""
        if detection_context:
            context = f"\nDetection data: {json.dumps(detection_context)}"

        prev = ""
        if previous_commentary:
            prev = f"\nPrevious observation: \"{previous_commentary}\""

        prompt = (
            "You are a highly detailed security camera narrator. Structure your description:\n\n"
            "1. **PEOPLE**: For each person: hair (color, style, length), skin tone, estimated age, "
            "build, clothing (colors, type, fit, patterns), footwear, accessories (glasses, jewelry, "
            "watches, bags, hats), what they are holding, exact pose and posture, position in frame "
            "(left/right/center, distance from camera), orientation, facial expression.\n\n"
            "2. **OBJECTS & ENVIRONMENT**: Each object: type, brand, color, position. Background: "
            "indoor/outdoor, room type, furniture, lighting, time of day cues, any visible text.\n\n"
            "3. **ACTIVITY**: Motion, interactions, changes since last observation." + context + prev
        )

        try:
            payload = {
                "model": self.model,
                "prompt": prompt,
                "images": [img_b64],
                "stream": False,
                "options": {
                    "num_predict": 300,
                    "temperature": 0.3
                }
            }
            response = requests.post(
                f"{self.base_url}/generate",
                json=payload,
                timeout=15
            )
            if response.status_code == 200:
                return response.json().get('response', 'No response from model.')
            return f"Error: Ollama returned status {response.status_code}"
        except requests.exceptions.Timeout:
            return self._fallback_commentary(detection_context)
        except requests.exceptions.ConnectionError:
            return "Cannot connect to Ollama. Make sure it is running on localhost:11434."
        except Exception as e:
            return f"AI error: {str(e)}"


class OpenAIAssistant:
    def __init__(self, model=OPENAI_DEFAULT_MODEL):
        self.model = model
        self._available = bool(OPENAI_API_KEY)

    @property
    def available(self):
        return self._available

    @staticmethod
    def _fallback_commentary(detection_context):
        return AIAssistant._fallback_commentary(detection_context)

    @staticmethod
    def _encode_frame(frame):
        return AIAssistant._encode_frame(frame)

    def analyze_scene(self, frame, detection_context=None, previous_commentary=None):
        if not self._available:
            return "OpenAI API key not set. Set OPENAI_API_KEY environment variable."

        img_b64 = self._encode_frame(frame)

        context = ""
        if detection_context:
            context = f"\nDetection data: {json.dumps(detection_context)}"

        prev = ""
        if previous_commentary:
            prev = f"\nPrevious observation: \"{previous_commentary}\""

        prompt = (
            "You are a highly detailed security camera narrator. Structure your description:\n\n"
            "1. **PEOPLE**: For each person: hair (color, style, length), skin tone, estimated age, "
            "build, clothing (colors, type, fit, patterns), footwear, accessories (glasses, jewelry, "
            "watches, bags, hats), what they are holding, exact pose and posture, position in frame "
            "(left/right/center, distance from camera), orientation, facial expression.\n\n"
            "2. **OBJECTS & ENVIRONMENT**: Each object: type, brand, color, position. Background: "
            "indoor/outdoor, room type, furniture, lighting, time of day cues, any visible text.\n\n"
            "3. **ACTIVITY**: Motion, interactions, changes since last observation." + context + prev
        )

        try:
            from openai import OpenAI
            client = OpenAI(api_key=OPENAI_API_KEY)
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{img_b64}",
                                    "detail": "low"
                                }
                            }
                        ]
                    }
                ],
                max_tokens=300,
                temperature=0.3
            )
            return response.choices[0].message.content or "No response from model."
        except Exception as e:
            return f"OpenAI error: {str(e)}"


class AIWorker(QThread):
    analysis_ready = pyqtSignal(str)
    worker_error = pyqtSignal(str)

    def __init__(self, provider='ollama', model='llava', parent=None):
        super().__init__(parent)
        self.provider = provider
        self.model = model
        self._assistant = None
        self._fallback_assistant = None
        self._pending_frame = None
        self._pending_context = None
        self._pending_prev_commentary = None
        self._running = False

    def run(self):
        try:
            if self.provider == 'openai':
                self._assistant = OpenAIAssistant(model=self.model)
                self._fallback_assistant = AIAssistant(model='llava')
            else:
                self._assistant = AIAssistant(model=self.model)
                self._fallback_assistant = OpenAIAssistant(model='gpt-4o')
        except Exception as e:
            self.worker_error.emit(f"Failed to initialize AI: {e}")
            return

        self._running = True
        while self._running:
            if self._pending_frame is not None:
                frame = self._pending_frame
                context = self._pending_context
                prev = self._pending_prev_commentary
                self._pending_frame = None
                self._pending_context = None
                self._pending_prev_commentary = None
                try:
                    result = self._assistant.analyze_scene(frame, context, prev)
                    if self._is_error_result(result) and self._fallback_assistant and self._fallback_assistant.available:
                        result = self._fallback_assistant.analyze_scene(frame, context, prev)
                    self.analysis_ready.emit(result)
                except Exception as e:
                    if self._fallback_assistant and self._fallback_assistant.available:
                        try:
                            result = self._fallback_assistant.analyze_scene(frame, context, prev)
                            self.analysis_ready.emit(result)
                        except Exception as e2:
                            self.worker_error.emit(str(e2))
                    else:
                        self.worker_error.emit(str(e))
            else:
                self.msleep(50)

    @staticmethod
    def _is_error_result(result):
        if not result:
            return True
        lowered = result.lower().strip()
        if lowered.startswith(("error:", "cannot connect", "not set", "ai error", "openai error")):
            return True
        if any(str(n) in lowered for n in (401, 403, 429, 500, 502, 503)):
            return True
        if any(kw in lowered for kw in ("insufficient_quota", "rate limit exceeded", "api key not")):
            return True
        return False

    def request_analysis(self, frame, context=None, previous_commentary=None):
        self._pending_frame = frame.copy()
        self._pending_context = context
        self._pending_prev_commentary = previous_commentary

    def stop(self):
        self._running = False
        self.wait(3000)
