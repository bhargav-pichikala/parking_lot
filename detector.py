"""
Dual-Mode Computer Vision & Geometry Engine for PKLot Smart Parking Detection.

Mode A (YOLOv8s + Exact XML Polygons):
    Runs `yolov8s.pt` (imgsz=960, conf=0.20, vehicle classes [2, 3, 5, 7]) and checks
    polygon overlap / center-point inclusion strictly against exact PKLot `.xml` bays.

Mode B (Slot Crop Classifier + Ground Truth):
    Perspective-crops each exact XML bay polygon and classifies Empty vs Occupied
    using OpenCV edge density and color/texture variance, while reporting live
    accuracy against the XML ground-truth labels.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import time
from typing import Sequence

import cv2
import numpy as np
from shapely.geometry import Point, Polygon, box
from sklearn.ensemble import HistGradientBoostingClassifier
from ultralytics import YOLO

from dataset_loader import PKLotSpace

# COCO class IDs for vehicles: car (2), motorcycle (3), bus (5), truck (7)
VEHICLE_CLASS_IDS = (2, 3, 5, 7)
VEHICLE_CLASS_NAMES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

MODE_YOLO_XML = "Mode A: YOLOv8s + Exact XML Polygons"
MODE_CROP_CLASSIFIER = "Mode B: Slot Crop Classifier + Ground Truth"


class SlotStatus(str, Enum):
    FREE = "FREE"
    OCCUPIED = "OCCUPIED"
    IMPROPER = "IMPROPER"


# BGR colors for OpenCV rendering
STATUS_COLORS: dict[SlotStatus, tuple[int, int, int]] = {
    SlotStatus.FREE: (0, 200, 0),       # Green
    SlotStatus.OCCUPIED: (0, 0, 230),   # Red
    SlotStatus.IMPROPER: (0, 180, 255), # Yellow/Orange
}


@dataclass
class VehicleDetection:
    """Represents a single detected vehicle bounding box."""

    bbox: tuple[float, float, float, float]  # (x1, y1, x2, y2)
    class_id: int
    class_name: str
    confidence: float


@dataclass
class SlotDefinition:
    """Static geometry and optional ground-truth label of a PKLot parking bay."""

    slot_id: str
    points: np.ndarray  # shape (N, 2), int32
    polygon: Polygon
    occupied_gt: bool | None = None


@dataclass
class SlotTracker:
    """Tracks raw and temporally debounced state for a single parking bay."""

    slot_id: str
    committed_status: SlotStatus = SlotStatus.FREE
    pending_status: SlotStatus = SlotStatus.FREE
    pending_count: int = 0
    current_overlap: float = 0.0


@dataclass
class FrameAnalysisResult:
    """Structured output from processing a single PKLot frame."""

    annotated_frame: np.ndarray
    detections: list[VehicleDetection]
    slot_statuses: dict[str, SlotStatus]
    free_slots: list[str]
    occupied_slots: list[str]
    improper_slots: list[str]
    free_list_changed: bool
    newly_freed_slots: list[str] = field(default_factory=list)
    new_improper_slots: list[str] = field(default_factory=list)
    accuracy_pct: float | None = None
    gt_evaluated_count: int = 0


class ParkingDetector:
    """Dual-mode parking bay detector operating strictly on exact PKLot XML polygons."""

    def __init__(
        self,
        model_path: str = "yolov8s.pt",
        overlap_threshold: float = 0.20,
        improper_primary_threshold: float = 0.30,
        improper_secondary_threshold: float = 0.30,
        debounce_frames: int = 2,
        conf_threshold: float = 0.10,
        iou_threshold: float = 0.45,
        imgsz: int = 1280,
        inference_mode: str = MODE_CROP_CLASSIFIER,
    ) -> None:
        self.model_path = model_path
        self.overlap_threshold = overlap_threshold
        self.improper_primary_threshold = improper_primary_threshold
        self.improper_secondary_threshold = improper_secondary_threshold
        self.debounce_frames = max(1, debounce_frames)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.imgsz = imgsz
        self.inference_mode = inference_mode

        self.slot_defs: list[SlotDefinition] = []
        self.trackers: dict[str, SlotTracker] = {}
        self._prev_free_slots: list[str] | None = None
        self._prev_improper_slots: set[str] = set()

        self._model: YOLO | None = None
        self._crop_clf: HistGradientBoostingClassifier | None = None
        self._clf_dataset_key: str | None = None

    def _get_model(self) -> YOLO:
        """Lazy-load YOLOv8s model on first Mode A inference."""
        if self._model is None:
            self._model = YOLO(self.model_path)
        return self._model

    def set_xml_spaces(self, spaces: Sequence[PKLotSpace]) -> None:
        """Load exact 4-point polygons and ground-truth labels from parsed PKLot XML."""
        new_defs: list[SlotDefinition] = []
        active_ids: set[str] = set()

        for sp in spaces:
            pts = np.array(sp.points, dtype=np.int32)
            poly = Polygon(pts)
            if not poly.is_valid:
                poly = poly.buffer(0)
            new_defs.append(
                SlotDefinition(
                    slot_id=sp.slot_id,
                    points=pts,
                    polygon=poly,
                    occupied_gt=sp.occupied_gt,
                )
            )
            active_ids.add(sp.slot_id)
            if sp.slot_id not in self.trackers:
                self.trackers[sp.slot_id] = SlotTracker(slot_id=sp.slot_id)

        # Remove trackers for slots not present in current XML
        for old_id in list(self.trackers.keys()):
            if old_id not in active_ids:
                del self.trackers[old_id]

        self.slot_defs = new_defs

    def reset_state(self) -> None:
        """Reset temporal debouncing and notification tracking state."""
        for tracker in self.trackers.values():
            tracker.committed_status = SlotStatus.FREE
            tracker.pending_status = SlotStatus.FREE
            tracker.pending_count = 0
            tracker.current_overlap = 0.0
        self._prev_free_slots = None
        self._prev_improper_slots.clear()

    def detect_vehicles(self, frame: np.ndarray) -> list[VehicleDetection]:
        """Run YOLOv8s inference filtered to vehicle classes [2, 3, 5, 7]."""
        model = self._get_model()
        results = model.predict(
            frame,
            classes=list(VEHICLE_CLASS_IDS),
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            imgsz=self.imgsz,
            verbose=False,
        )
        detections: list[VehicleDetection] = []
        if not results:
            return detections

        boxes = results[0].boxes
        if boxes is None:
            return detections

        for b in boxes:
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            cls_id = int(b.cls[0].item())
            conf = float(b.conf[0].item())
            detections.append(
                VehicleDetection(
                    bbox=(x1, y1, x2, y2),
                    class_id=cls_id,
                    class_name=VEHICLE_CLASS_NAMES.get(cls_id, "vehicle"),
                    confidence=conf,
                )
            )
        return detections

    def _evaluate_yolo_statuses(
        self, detections: Sequence[VehicleDetection]
    ) -> tuple[dict[str, SlotStatus], dict[str, float]]:
        """Mode A: Evaluate exact XML bay polygons against YOLOv8s vehicle detections."""
        max_overlaps: dict[str, float] = {s.slot_id: 0.0 for s in self.slot_defs}
        improper_slot_ids: set[str] = set()
        center_occupied_ids: set[str] = set()
        slot_by_id = {s.slot_id: s for s in self.slot_defs}

        for det in detections:
            x1, y1, x2, y2 = det.bbox
            veh_poly = box(x1, y1, x2, y2)
            if veh_poly.area <= 0:
                continue

            center_pt = Point((x1 + x2) * 0.5, (y1 + y2) * 0.5)
            vehicle_overlaps: list[tuple[str, float]] = []

            for slot in self.slot_defs:
                slot_area = slot.polygon.area
                if slot_area <= 0:
                    continue
                if slot.polygon.covers(center_pt):
                    center_occupied_ids.add(slot.slot_id)
                inter_area = veh_poly.intersection(slot.polygon).area
                ratio = inter_area / slot_area
                if ratio > max_overlaps[slot.slot_id]:
                    max_overlaps[slot.slot_id] = ratio
                if ratio >= self.improper_secondary_threshold:
                    vehicle_overlaps.append((slot.slot_id, ratio))

            # Improper parking: single vehicle spans 2+ non-overlapping XML bays (>= 0.30 each)
            if len(vehicle_overlaps) >= 2:
                qualifying = [
                    (sid, r) for sid, r in vehicle_overlaps if r >= self.improper_primary_threshold
                ]
                for i in range(len(qualifying)):
                    for j in range(i + 1, len(qualifying)):
                        sid_a, _ = qualifying[i]
                        sid_b, _ = qualifying[j]
                        poly_a = slot_by_id[sid_a].polygon
                        poly_b = slot_by_id[sid_b].polygon
                        min_area = min(poly_a.area, poly_b.area)
                        slot_overlap = (
                            poly_a.intersection(poly_b).area / min_area if min_area > 0 else 0.0
                        )
                        if slot_overlap < 0.20:
                            improper_slot_ids.add(sid_a)
                            improper_slot_ids.add(sid_b)

        raw_statuses: dict[str, SlotStatus] = {}
        for slot in self.slot_defs:
            sid = slot.slot_id
            if sid in improper_slot_ids:
                raw_statuses[sid] = SlotStatus.IMPROPER
            elif max_overlaps[sid] >= self.overlap_threshold or sid in center_occupied_ids:
                raw_statuses[sid] = SlotStatus.OCCUPIED
            else:
                raw_statuses[sid] = SlotStatus.FREE

        return raw_statuses, max_overlaps

    @staticmethod
    def _extract_bay_features(frame: np.ndarray, pts: np.ndarray) -> np.ndarray:
        """
        Resize/warp an exact bay polygon to 48x48 and extract:
          - HSV color histograms (8 bins/channel -> 24 features)
          - Grayscale mean, std, percentiles (10, 25, 50, 75, 90 -> 7 features)
          - Sobel edge magnitude stats (mean, std, p90, high-edge ratio -> 4 features)
          - Center-vs-border contrast in Gray & HSV (6 features)
        """
        if len(pts) >= 4:
            src = pts[:4].astype(np.float32)
            dst = np.array([[0, 0], [47, 0], [47, 47], [0, 47]], dtype=np.float32)
            mat = cv2.getPerspectiveTransform(src, dst)
            patch = cv2.warpPerspective(frame, mat, (48, 48))
        else:
            x, y, w, h = cv2.boundingRect(pts)
            crop = frame[max(0, y):y + max(1, h), max(0, x):x + max(1, w)]
            patch = cv2.resize(crop, (48, 48))

        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)

        # 1. HSV histograms (normalized)
        h_hist = cv2.calcHist([hsv], [0], None, [8], [0, 180]).flatten()
        s_hist = cv2.calcHist([hsv], [1], None, [8], [0, 256]).flatten()
        v_hist = cv2.calcHist([hsv], [2], None, [8], [0, 256]).flatten()
        hsv_feats = np.concatenate([h_hist, s_hist, v_hist]) / float(48 * 48)

        # 2. Grayscale distribution stats
        pcts = np.percentile(gray, [10, 25, 50, 75, 90])
        gray_feats = np.array([float(np.mean(gray)), float(np.std(gray)), *pcts], dtype=np.float32)

        # 3. Sobel gradient magnitude stats
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.hypot(gx, gy)
        sobel_feats = np.array(
            [
                float(np.mean(mag)),
                float(np.std(mag)),
                float(np.percentile(mag, 90)),
                float(np.mean(mag > 40.0)),
            ],
            dtype=np.float32,
        )

        # 4. Center (16x16) vs border contrast
        center_mask = np.zeros((48, 48), dtype=bool)
        center_mask[12:36, 12:36] = True
        c_gray = gray[center_mask]
        b_gray = gray[~center_mask]
        c_sat = hsv[:, :, 1][center_mask].astype(np.float32)
        b_sat = hsv[:, :, 1][~center_mask].astype(np.float32)
        c_val = hsv[:, :, 2][center_mask].astype(np.float32)
        b_val = hsv[:, :, 2][~center_mask].astype(np.float32)

        contrast_feats = np.array(
            [
                abs(float(np.mean(c_gray)) - float(np.mean(b_gray))),
                float(np.std(c_gray)) / (float(np.std(b_gray)) + 1.0),
                abs(float(np.mean(c_sat)) - float(np.mean(b_sat))),
                float(np.mean(c_sat)),
                abs(float(np.mean(c_val)) - float(np.mean(b_val))),
                float(np.std(c_val)),
            ],
            dtype=np.float32,
        )

        return np.concatenate([hsv_feats, gray_feats, sobel_feats, contrast_feats]).astype(np.float32)

    def fit_crop_classifier(
        self,
        training_samples: Sequence[tuple[np.ndarray, Sequence[PKLotSpace]]],
        dataset_key: str = "",
    ) -> tuple[int, float]:
        """
        Train a fast HistGradientBoostingClassifier on labeled bay crops from the
        provided frames. Returns `(num_bay_samples, elapsed_seconds)`.
        """
        t0 = time.perf_counter()
        features: list[np.ndarray] = []
        labels: list[int] = []

        for frame, spaces in training_samples:
            if frame is None:
                continue
            for sp in spaces:
                if sp.occupied_gt is None:
                    continue
                pts = np.array(sp.points, dtype=np.int32)
                features.append(self._extract_bay_features(frame, pts))
                labels.append(1 if sp.occupied_gt else 0)

        if len(features) < 4 or len(set(labels)) < 2:
            self._crop_clf = None
            return len(features), time.perf_counter() - t0

        X = np.vstack(features)
        y = np.array(labels, dtype=np.int32)
        clf = HistGradientBoostingClassifier(
            max_iter=120,
            max_depth=6,
            learning_rate=0.1,
            random_state=42,
        )
        clf.fit(X, y)
        self._crop_clf = clf
        self._clf_dataset_key = dataset_key
        return len(features), time.perf_counter() - t0

    def _evaluate_crop_statuses(
        self, frame: np.ndarray
    ) -> tuple[dict[str, SlotStatus], dict[str, float]]:
        """Mode B: Classify all exact XML bay polygons using the self-calibrated ML classifier."""
        raw_statuses: dict[str, SlotStatus] = {}
        scores: dict[str, float] = {}
        if not self.slot_defs:
            return raw_statuses, scores

        feats = np.vstack([self._extract_bay_features(frame, s.points) for s in self.slot_defs])
        if self._crop_clf is not None:
            probs = self._crop_clf.predict_proba(feats)[:, 1]
            for slot, prob in zip(self.slot_defs, probs):
                p = float(prob)
                raw_statuses[slot.slot_id] = SlotStatus.OCCUPIED if p >= 0.5 else SlotStatus.FREE
                scores[slot.slot_id] = round(p, 3)
        else:
            # Fallback if no ground-truth labels were available to train
            for slot, f in zip(self.slot_defs, feats):
                # sobel mean is index 31, gray std is index 25
                score = min(1.0, float(f[25]) / 35.0)
                raw_statuses[slot.slot_id] = SlotStatus.OCCUPIED if score >= 0.55 else SlotStatus.FREE
                scores[slot.slot_id] = round(score, 3)
        return raw_statuses, scores

    def _apply_debouncing(
        self, raw_statuses: dict[str, SlotStatus], scores: dict[str, float]
    ) -> None:
        """Commit a status change only after `debounce_frames` consistent frames."""
        for sid, raw_status in raw_statuses.items():
            tracker = self.trackers[sid]
            tracker.current_overlap = scores[sid]

            if raw_status == tracker.committed_status:
                tracker.pending_status = raw_status
                tracker.pending_count = 0
                continue

            if raw_status == tracker.pending_status:
                tracker.pending_count += 1
            else:
                tracker.pending_status = raw_status
                tracker.pending_count = 1

            if tracker.pending_count >= self.debounce_frames:
                tracker.committed_status = raw_status
                tracker.pending_count = 0

    def annotate_frame(
        self,
        frame: np.ndarray,
        detections: Sequence[VehicleDetection],
        draw_vehicles: bool = False,
    ) -> np.ndarray:
        """Render clean translucent bay polygons, slot IDs, and optional raw YOLO boxes."""
        canvas = frame.copy()
        overlay = canvas.copy()

        for slot in self.slot_defs:
            status = self.trackers[slot.slot_id].committed_status
            cv2.fillPoly(overlay, [slot.points], STATUS_COLORS[status])

        cv2.addWeighted(overlay, 0.22, canvas, 0.78, 0, canvas)

        for slot in self.slot_defs:
            status = self.trackers[slot.slot_id].committed_status
            color = STATUS_COLORS[status]
            cv2.polylines(canvas, [slot.points], isClosed=True, color=color, thickness=1)

            cx, cy = slot.points.mean(axis=0).astype(int)
            label = f"#{slot.slot_id}"
            cv2.rectangle(canvas, (cx - 14, cy - 9), (cx + 14, cy + 6), (18, 18, 18), -1)
            cv2.putText(
                canvas,
                label,
                (cx - 11, cy + 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.34,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        if draw_vehicles:
            for det in detections:
                x1, y1, x2, y2 = map(int, det.bbox)
                cv2.rectangle(canvas, (x1, y1), (x2, y2), (255, 200, 60), 2)
                tag = f"{det.class_name} {det.confidence:.2f}"
                cv2.putText(
                    canvas,
                    tag,
                    (x1, max(16, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 200, 60),
                    1,
                    cv2.LINE_AA,
                )

        return canvas

    def process_frame(
        self,
        frame: np.ndarray,
        xml_spaces: Sequence[PKLotSpace] | None = None,
        detections_override: Sequence[VehicleDetection] | None = None,
        draw_vehicles: bool = False,
    ) -> FrameAnalysisResult:
        """Process one PKLot frame using Mode A (YOLOv8s+XML) or Mode B (Crop Classifier)."""
        if xml_spaces is not None:
            self.set_xml_spaces(xml_spaces)

        if self.inference_mode == MODE_CROP_CLASSIFIER:
            detections: list[VehicleDetection] = []
            raw_statuses, scores = self._evaluate_crop_statuses(frame)
        else:
            detections = (
                list(detections_override)
                if detections_override is not None
                else self.detect_vehicles(frame)
            )
            raw_statuses, scores = self._evaluate_yolo_statuses(detections)

        self._apply_debouncing(raw_statuses, scores)

        slot_statuses: dict[str, SlotStatus] = {}
        free_slots: list[str] = []
        occupied_slots: list[str] = []
        improper_slots: list[str] = []

        gt_correct = 0
        gt_total = 0

        for slot in self.slot_defs:
            sid = slot.slot_id
            status = self.trackers[sid].committed_status
            slot_statuses[sid] = status
            if status == SlotStatus.FREE:
                free_slots.append(sid)
            elif status == SlotStatus.OCCUPIED:
                occupied_slots.append(sid)
            else:
                improper_slots.append(sid)

            if slot.occupied_gt is not None:
                gt_total += 1
                pred_occ = status != SlotStatus.FREE
                if pred_occ == slot.occupied_gt:
                    gt_correct += 1

        accuracy_pct = (gt_correct / gt_total * 100.0) if gt_total > 0 else None

        free_list_changed = (
            self._prev_free_slots is not None and free_slots != self._prev_free_slots
        )
        newly_freed_slots = (
            [sid for sid in free_slots if sid not in set(self._prev_free_slots)]
            if self._prev_free_slots is not None
            else []
        )
        self._prev_free_slots = list(free_slots)

        current_improper_set = set(improper_slots)
        new_improper_slots = sorted(current_improper_set - self._prev_improper_slots)
        self._prev_improper_slots = current_improper_set

        annotated = self.annotate_frame(frame, detections, draw_vehicles=draw_vehicles)

        return FrameAnalysisResult(
            annotated_frame=annotated,
            detections=detections,
            slot_statuses=slot_statuses,
            free_slots=free_slots,
            occupied_slots=occupied_slots,
            improper_slots=improper_slots,
            free_list_changed=free_list_changed,
            newly_freed_slots=newly_freed_slots,
            new_improper_slots=new_improper_slots,
            accuracy_pct=accuracy_pct,
            gt_evaluated_count=gt_total,
        )
