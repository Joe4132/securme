import cv2
import numpy as np
import mediapipe as mp
from PyQt6.QtCore import QThread, pyqtSignal


class ActivityDetector:
    def __init__(self):
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        self.pose = self.mp_pose.Pose(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
            model_complexity=1
        )
        self._prev_hip_center = None
        self._fall_velocity_buffer = []

    def detect(self, frame, person_detections):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.pose.process(rgb)

        activities = {}
        annotated_frame = frame.copy()

        if results.pose_landmarks:
            self.mp_drawing.draw_landmarks(
                annotated_frame,
                results.pose_landmarks,
                self.mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=self.mp_drawing_styles.get_default_pose_landmarks_style()
            )

            h, w, _ = frame.shape
            landmarks = results.pose_landmarks.landmark

            hip_center = np.array([
                (landmarks[self.mp_pose.PoseLandmark.LEFT_HIP.value].x +
                 landmarks[self.mp_pose.PoseLandmark.RIGHT_HIP.value].x) / 2,
                (landmarks[self.mp_pose.PoseLandmark.LEFT_HIP.value].y +
                 landmarks[self.mp_pose.PoseLandmark.RIGHT_HIP.value].y) / 2
            ])

            activity = self._classify_activity(landmarks, hip_center)
            fall_detected = self._check_fall(hip_center)

            if fall_detected:
                activity = 'Falling'

            person_id = self._match_person_to_pose(person_detections, landmarks, w, h)

            activities[person_id if person_id is not None else 0] = {
                'activity': activity,
                'landmarks': landmarks,
                'fall_detected': fall_detected
            }

            if activity in ('Waving', 'Raising Hands'):
                self._draw_activity_text(annotated_frame, activity, landmarks, w, h)

        return activities, results.pose_landmarks, annotated_frame

    def _classify_activity(self, landmarks, hip_center):
        nose = landmarks[self.mp_pose.PoseLandmark.NOSE.value]
        left_shoulder = landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER.value]
        right_shoulder = landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
        left_hip = landmarks[self.mp_pose.PoseLandmark.LEFT_HIP.value]
        right_hip = landmarks[self.mp_pose.PoseLandmark.RIGHT_HIP.value]
        left_knee = landmarks[self.mp_pose.PoseLandmark.LEFT_KNEE.value]
        right_knee = landmarks[self.mp_pose.PoseLandmark.RIGHT_KNEE.value]
        left_ankle = landmarks[self.mp_pose.PoseLandmark.LEFT_ANKLE.value]
        right_ankle = landmarks[self.mp_pose.PoseLandmark.RIGHT_ANKLE.value]
        left_wrist = landmarks[self.mp_pose.PoseLandmark.LEFT_WRIST.value]
        right_wrist = landmarks[self.mp_pose.PoseLandmark.RIGHT_WRIST.value]
        left_elbow = landmarks[self.mp_pose.PoseLandmark.LEFT_ELBOW.value]
        right_elbow = landmarks[self.mp_pose.PoseLandmark.RIGHT_ELBOW.value]

        shoulder_center = np.array([
            (left_shoulder.x + right_shoulder.x) / 2,
            (left_shoulder.y + right_shoulder.y) / 2
        ])

        torso_vector = shoulder_center - hip_center
        vertical = np.array([0, -1])
        cos_angle = np.dot(torso_vector, vertical) / (
            np.linalg.norm(torso_vector) * np.linalg.norm(vertical) + 1e-6
        )
        torso_angle = np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0)))

        if torso_angle > 45:
            return 'Falling'

        left_arm_up = left_wrist.y < left_shoulder.y and left_wrist.y < nose.y
        right_arm_up = right_wrist.y < right_shoulder.y and right_wrist.y < nose.y

        if left_arm_up and right_arm_up:
            return 'Raising Hands'
        if left_arm_up or right_arm_up:
            return 'Waving'

        hip_angle_left = self._angle_between(
            left_shoulder, left_hip, left_knee
        )
        hip_angle_right = self._angle_between(
            right_shoulder, right_hip, right_knee
        )
        knee_angle_left = self._angle_between(
            left_hip, left_knee, left_ankle
        )
        knee_angle_right = self._angle_between(
            right_hip, right_knee, right_ankle
        )

        avg_knee = (knee_angle_left + knee_angle_right) / 2
        avg_hip = (hip_angle_left + hip_angle_right) / 2

        if avg_knee < 120 and avg_hip < 130:
            return 'Sitting'

        return 'Standing'

    def _check_fall(self, hip_center):
        if self._prev_hip_center is not None:
            velocity = np.linalg.norm(hip_center - self._prev_hip_center)
            self._fall_velocity_buffer.append(velocity)
            if len(self._fall_velocity_buffer) > 5:
                self._fall_velocity_buffer.pop(0)
            avg_velocity = np.mean(self._fall_velocity_buffer)
            if avg_velocity > 0.15:
                self._prev_hip_center = hip_center
                return True
        self._prev_hip_center = hip_center
        return False

    @staticmethod
    def _angle_between(a, b, c):
        ba = np.array([a.x - b.x, a.y - b.y])
        bc = np.array([c.x - b.x, c.y - b.y])
        cosine = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
        return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))

    @staticmethod
    def _match_person_to_pose(person_detections, landmarks, w, h):
        if not person_detections:
            return None
        nose = landmarks[mp.solutions.pose.PoseLandmark.NOSE.value]
        nose_x, nose_y = nose.x * w, nose.y * h
        min_dist = float('inf')
        closest_id = None
        for p in person_detections:
            bx1, by1, bx2, by2 = p['bbox']
            cx = (bx1 + bx2) / 2
            cy = (by1 + by2) / 2
            dist = np.sqrt((cx - nose_x) ** 2 + (cy - nose_y) ** 2)
            if dist < min_dist and cx < w and cy < h:
                min_dist = dist
                closest_id = p.get('track_id', 0)
        return closest_id

    @staticmethod
    def _draw_activity_text(frame, activity, landmarks, w, h):
        nose = landmarks[mp.solutions.pose.PoseLandmark.NOSE.value]
        x, y = int(nose.x * w), max(int(nose.y * h) - 50, 0)
        cv2.putText(frame, activity, (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    def close(self):
        self.pose.close()


class ActivityWorker(QThread):
    activity_ready = pyqtSignal(object)
    activity_error = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._detector = None
        self._pending_frame = None
        self._pending_persons = []
        self._running = False
        self._skip_counter = 0

    def run(self):
        try:
            self._detector = ActivityDetector()
        except Exception as e:
            self.activity_error.emit(str(e))
            return

        self._running = True
        while self._running:
            if self._pending_frame is not None:
                self._skip_counter += 1
                if self._skip_counter % 3 == 0:
                    frame = self._pending_frame
                    persons = self._pending_persons
                    self._pending_frame = None
                    self._pending_persons = []
                    try:
                        activities, landmarks, annotated = self._detector.detect(frame, persons)
                        self.activity_ready.emit({
                            'activities': activities,
                            'annotated_frame': annotated,
                            'has_pose': landmarks is not None
                        })
                    except Exception as e:
                        self.activity_error.emit(str(e))
            else:
                self.msleep(10)

    def submit_frame(self, frame, person_detections):
        self._pending_frame = frame
        self._pending_persons = person_detections

    def stop(self):
        self._running = False
        if self._detector:
            self._detector.close()
        self.wait(2000)
