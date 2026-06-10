import os
import json
import cv2
import numpy as np
from datetime import datetime
from collections import defaultdict
from PyQt6.QtCore import QObject, pyqtSignal


class AlertManager(QObject):
    alert_triggered = pyqtSignal(dict)
    evidence_saved = pyqtSignal(str)

    def __init__(self, screenshots_dir='screenshots', logs_dir='logs'):
        super().__init__()
        self.screenshots_dir = screenshots_dir
        self.logs_dir = logs_dir
        os.makedirs(screenshots_dir, exist_ok=True)
        os.makedirs(logs_dir, exist_ok=True)

        self.restricted_zones = []
        self.person_presence = {}
        self.stay_threshold = 60
        self.alert_history = []
        self.max_alerts = 100
        self._recent_alerts = defaultdict(list)
        self._alert_cooldown = 30
        self._track_cooldown = defaultdict(lambda: defaultdict(float))
        self._consecutive_detections = defaultdict(int)
        self._min_consecutive = 3

        self._log_file = os.path.join(logs_dir, f"alerts_{datetime.now().strftime('%Y%m%d')}.log")
        self._init_log()

    def _init_log(self):
        if not os.path.exists(self._log_file):
            with open(self._log_file, 'w') as f:
                f.write("timestamp,type,description,image_path\n")

    def set_restricted_zones(self, zones):
        self.restricted_zones = zones

    def check_alerts(self, tracked_objects, activities, frame):
        alerts = []
        now = datetime.now()

        person_tracks = [t for t in tracked_objects if t['class_name'] == 'person']

        alerts.extend(self._check_restricted_area(person_tracks, frame, now))
        alerts.extend(self._check_long_stay(person_tracks, now))
        alerts.extend(self._check_running(tracked_objects))
        alerts.extend(self._check_activities(activities, frame, now))
        alerts.extend(self._check_fighting(person_tracks, activities, frame, now))
        alerts.extend(self._check_unknown_objects(tracked_objects, frame, now))

        for alert in alerts:
            if self._should_trigger(alert):
                self.alert_triggered.emit(alert)
                self.alert_history.append(alert)
                self._log_alert(alert)
                if len(self.alert_history) > self.max_alerts:
                    self.alert_history.pop(0)

        return alerts

    def _should_trigger(self, alert):
        alert_type = alert['type']
        now = datetime.now()
        now_ts = now.timestamp()

        recent = self._recent_alerts[alert_type]
        recent = [t for t in recent if (now - t).total_seconds() < self._alert_cooldown]
        self._recent_alerts[alert_type] = recent
        if recent:
            self._consecutive_detections[alert_type] = 0
            return False

        tid = str(alert.get('track_id', ''))
        last = self._track_cooldown[alert_type].get(tid, 0)
        if now_ts - last < self._alert_cooldown:
            return False

        key = f"{alert_type}_{tid}"
        self._consecutive_detections[key] = self._consecutive_detections.get(key, 0) + 1
        if self._consecutive_detections[key] < self._min_consecutive:
            return False

        self._consecutive_detections[key] = 0
        self._recent_alerts[alert_type].append(now)
        self._track_cooldown[alert_type][tid] = now_ts
        return True

    def _check_restricted_area(self, person_tracks, frame, now):
        alerts = []
        if not self.restricted_zones:
            return alerts

        for track in person_tracks:
            bx1, by1, bx2, by2 = track['bbox']
            cx = (bx1 + bx2) / 2
            cy = (by1 + by2) / 2

            for zone in self.restricted_zones:
                rx1, ry1, rx2, ry2 = zone['bbox']
                if rx1 <= cx <= rx2 and ry1 <= cy <= ry2:
                    alerts.append({
                        'type': 'Restricted Area',
                        'severity': 'high',
                        'timestamp': now.strftime('%H:%M:%S'),
                        'message': f"Person #{track['track_id']} entered restricted zone '{zone['name']}'",
                        'track_id': track['track_id']
                    })
                    self._save_evidence(frame, 'restricted_area', track)
        return alerts

    def _check_long_stay(self, person_tracks, now):
        alerts = []
        for track in person_tracks:
            tid = track['track_id']
            if tid not in self.person_presence:
                self.person_presence[tid] = now
            else:
                duration = (now - self.person_presence[tid]).total_seconds()
                if duration > self.stay_threshold:
                    alerts.append({
                        'type': 'Long Stay',
                        'severity': 'medium',
                        'timestamp': now.strftime('%H:%M:%S'),
                        'message': f"Person #{tid} has been in view for {int(duration)} seconds",
                        'track_id': tid,
                        'duration': int(duration)
                    })
        return alerts

    def _check_running(self, tracked_objects):
        alerts = []
        for track in tracked_objects:
            if track['class_name'] == 'person' and track['velocity'] > 50:
                    alerts.append({
                        'type': 'Running',
                        'severity': 'high',
                        'timestamp': datetime.now().strftime('%H:%M:%S'),
                        'message': f"Person #{track['track_id']} is running (velocity: {track['velocity']:.1f})",
                        'track_id': track['track_id']
                    })
        return alerts

    def _check_activities(self, activities, frame, now):
        alerts = []
        for pid, info in activities.items():
            if info.get('fall_detected'):
                alerts.append({
                    'type': 'Fall Detected',
                    'severity': 'critical',
                    'timestamp': now.strftime('%H:%M:%S'),
                    'message': f"Person {pid} has fallen!",
                    'track_id': pid
                })
                self._save_evidence(frame, 'fall', {'track_id': pid})
        return alerts

    def _check_fighting(self, person_tracks, activities, frame, now):
        alerts = []
        if len(person_tracks) < 2:
            return alerts

        for i in range(len(person_tracks)):
            for j in range(i + 1, len(person_tracks)):
                p1 = person_tracks[i]
                p2 = person_tracks[j]
                iou = self._bbox_intersection(p1['bbox'], p2['bbox'])
                if iou > 0.25:
                    alerts.append({
                        'type': 'Fighting',
                        'severity': 'critical',
                        'timestamp': now.strftime('%H:%M:%S'),
                        'message': f"Possible fight: Persons #{p1['track_id']} and #{p2['track_id']} in close proximity",
                        'track_id': f"{p1['track_id']}_{p2['track_id']}"
                    })
                    self._save_evidence(frame, 'fighting', {'p1': p1['track_id'], 'p2': p2['track_id']})
        return alerts

    def _check_unknown_objects(self, tracked_objects, frame, now):
        alerts = []
        for track in tracked_objects:
            if track['class_name'] not in ('person', 'car', 'dog', 'cat', 'bird', 'horse') and \
               track.get('stationary_counter', 0) > 150:
                alerts.append({
                    'type': 'Unknown Object',
                    'severity': 'medium',
                    'timestamp': now.strftime('%H:%M:%S'),
                    'message': f"Unattended {track['class_name']} (#{track['track_id']}) detected",
                    'track_id': track['track_id']
                })
                self._save_evidence(frame, 'unknown_object', track)
        return alerts

    def _save_evidence(self, frame, alert_type, info):
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"{alert_type}_{timestamp}.jpg"
        filepath = os.path.join(self.screenshots_dir, filename)

        display = frame.copy()
        if 'bbox' in info:
            x1, y1, x2, y2 = map(int, info['bbox'])
            cv2.rectangle(display, (x1, y1), (x2, y2), (0, 0, 255), 3)

        cv2.imwrite(filepath, display)

        meta = {
            'timestamp': datetime.now().isoformat(),
            'type': alert_type,
            'info': str(info),
            'image': filename
        }
        metapath = filepath.replace('.jpg', '.json')
        with open(metapath, 'w') as f:
            json.dump(meta, f, indent=2)

        self.evidence_saved.emit(filepath)
        return filepath

    def _log_alert(self, alert):
        try:
            with open(self._log_file, 'a') as f:
                f.write(f"{alert['timestamp']},{alert['type']},{alert['message']},\n")
        except Exception:
            pass

    def _bbox_intersection(self, bbox1, bbox2):
        x1 = max(bbox1[0], bbox2[0])
        y1 = max(bbox1[1], bbox2[1])
        x2 = min(bbox1[2], bbox2[2])
        y2 = min(bbox1[3], bbox2[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
        area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
        return inter / min(area1, area2) if min(area1, area2) > 0 else 0

    def get_alert_summary(self):
        summary = defaultdict(int)
        for alert in self.alert_history[-50:]:
            summary[alert['type']] += 1
        return dict(summary)
