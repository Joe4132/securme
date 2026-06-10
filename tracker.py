import numpy as np
from collections import OrderedDict


class TrackedObject:
    def __init__(self, track_id, bbox, class_name, confidence):
        self.track_id = track_id
        self.class_name = class_name
        self.confidence = confidence
        self.bbox = bbox
        self.positions = [self._center(bbox)]
        self.last_seen = 0
        self.stationary_counter = 0
        self.velocity = 0.0

    @staticmethod
    def _center(bbox):
        return np.array([(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2])

    def update(self, bbox, confidence):
        new_center = self._center(bbox)
        displacement = np.linalg.norm(new_center - self._center(self.bbox))
        self.velocity = displacement
        self.bbox = bbox
        self.confidence = confidence
        self.positions.append(new_center)
        if len(self.positions) > 30:
            self.positions.pop(0)
        if displacement < 5:
            self.stationary_counter += 1
        else:
            self.stationary_counter = 0

    def get_smooth_velocity(self):
        if len(self.positions) < 2:
            return 0.0
        velocities = []
        for i in range(1, len(self.positions)):
            velocities.append(np.linalg.norm(self.positions[i] - self.positions[i-1]))
        return np.mean(velocities[-5:]) if velocities else 0.0


class ObjectTracker:
    def __init__(self, max_lost=30, iou_threshold=0.3):
        self.tracks = OrderedDict()
        self.next_id = 1
        self.max_lost = max_lost
        self.iou_threshold = iou_threshold
        self.frame_count = 0

    def update(self, detections):
        self.frame_count += 1
        matched_ids = set()

        if not self.tracks:
            for det in detections:
                track = TrackedObject(
                    self.next_id, det['bbox'], det['class_name'], det['confidence']
                )
                track.last_seen = self.frame_count
                self.tracks[self.next_id] = track
                det['track_id'] = self.next_id
                self.next_id += 1
            return self._get_active_tracks()

        unmatched_detections = list(detections)
        for track_id in list(self.tracks.keys()):
            track = self.tracks[track_id]
            best_iou = 0
            best_det_idx = -1

            for idx, det in enumerate(unmatched_detections):
                iou = self._compute_iou(track.bbox, det['bbox'])
                if iou > best_iou:
                    best_iou = iou
                    best_det_idx = idx

            if best_iou >= self.iou_threshold:
                best_det = unmatched_detections[best_det_idx]
                track.update(best_det['bbox'], best_det['confidence'])
                track.last_seen = self.frame_count
                best_det['track_id'] = track_id
                matched_ids.add(track_id)
                unmatched_detections.pop(best_det_idx)

        for det in unmatched_detections:
            track = TrackedObject(
                self.next_id, det['bbox'], det['class_name'], det['confidence']
            )
            track.last_seen = self.frame_count
            self.tracks[self.next_id] = track
            det['track_id'] = self.next_id
            self.next_id += 1

        stale_ids = []
        for track_id, track in self.tracks.items():
            if self.frame_count - track.last_seen > self.max_lost:
                stale_ids.append(track_id)
        for sid in stale_ids:
            del self.tracks[sid]

        return self._get_active_tracks()

    def _get_active_tracks(self):
        active = []
        for track_id, track in self.tracks.items():
            if self.frame_count - track.last_seen < 3:
                active.append({
                    'track_id': track.track_id,
                    'class_name': track.class_name,
                    'confidence': track.confidence,
                    'bbox': track.bbox,
                    'velocity': track.get_smooth_velocity(),
                    'stationary_counter': track.stationary_counter
                })
        return active

    @staticmethod
    def _compute_iou(box1, box2):
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        inter_area = max(0, x2 - x1) * max(0, y2 - y1)
        box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
        box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union_area = box1_area + box2_area - inter_area

        return inter_area / union_area if union_area > 0 else 0
