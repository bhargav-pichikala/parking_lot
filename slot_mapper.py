"""
Interactive Parking Slot Polygon Mapper.

Loads a reference image or the first frame of a parking lot video and lets
the user click 4 corners per parking slot to define polygons (A1, A2, ...).
Saves the resulting coordinates to `slots.json`.

Usage:
    python slot_mapper.py --video parking_lot.mp4
    python slot_mapper.py --source reference.jpg --output slots.json --row A
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
WINDOW_NAME = "Smart Parking Slot Mapper"


def load_reference_frame(source_path: str) -> np.ndarray:
    """Load an image or the first frame of a video file."""
    path = Path(source_path)
    if not path.exists():
        raise FileNotFoundError(f"Source file not found: {source_path}")

    if path.suffix.lower() in IMAGE_EXTENSIONS:
        frame = cv2.imread(str(path))
        if frame is None:
            raise ValueError(f"Could not decode image: {source_path}")
        return frame

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video source: {source_path}")
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise ValueError(f"Could not read first frame from video: {source_path}")
    return frame


class SlotMapper:
    """Manages interactive 4-corner polygon selection and JSON export."""

    def __init__(self, frame: np.ndarray, output_path: str, start_row: str = "A") -> None:
        self.base_frame = frame
        self.output_path = Path(output_path)
        self.row_char = start_row.upper()[0] if start_row else "A"
        self.col_index = 1

        self.slots: list[dict[str, Any]] = []
        self.current_points: list[list[int]] = []
        self.mouse_pos: tuple[int, int] | None = None

    def next_slot_id(self) -> str:
        """Return the ID that will be assigned to the next completed slot."""
        return f"{self.row_char}{self.col_index}"

    def advance_row(self) -> None:
        """Move to the next alphabetical row (e.g., A -> B) and reset index to 1."""
        next_ord = ord(self.row_char) + 1
        self.row_char = chr(next_ord) if next_ord <= ord("Z") else "A"
        self.col_index = 1

    def undo(self) -> None:
        """Undo the last clicked corner, or remove the last completed slot."""
        if self.current_points:
            self.current_points.pop()
            return
        if self.slots:
            removed = self.slots.pop()
            removed_id = str(removed["id"])
            # Restore row/col counter if the removed ID follows <ROW><NUM>
            if len(removed_id) >= 2 and removed_id[0].isalpha() and removed_id[1:].isdigit():
                self.row_char = removed_id[0]
                self.col_index = int(removed_id[1:])

    def reset(self, start_row: str = "A") -> None:
        """Clear all mapped slots and pending points."""
        self.slots.clear()
        self.current_points.clear()
        self.row_char = start_row.upper()[0] if start_row else "A"
        self.col_index = 1

    def save(self) -> None:
        """Write normalized slot coordinates (0..1) and reference frame dimensions to JSON."""
        height, width = self.base_frame.shape[:2]
        normalized_slots = [
            {
                "id": slot["id"],
                "points": [
                    [round(x / width, 6), round(y / height, 6)] for x, y in slot["points"]
                ],
            }
            for slot in self.slots
        ]
        payload = {
            "normalized": True,
            "frame_size": [width, height],
            "slots": normalized_slots,
        }
        self.output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved {len(self.slots)} normalized slot(s) to {self.output_path.resolve()}")

    def on_mouse(self, event: int, x: int, y: int, _flags: int, _param: Any) -> None:
        """Handle mouse clicks for adding corners or undoing."""
        self.mouse_pos = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            self.current_points.append([int(x), int(y)])
            if len(self.current_points) == 4:
                slot_id = self.next_slot_id()
                self.slots.append({"id": slot_id, "points": self.current_points.copy()})
                self.current_points.clear()
                self.col_index += 1
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.undo()

    def render(self) -> np.ndarray:
        """Render all completed polygons, in-progress corners, and HUD instructions."""
        canvas = self.base_frame.copy()
        overlay = canvas.copy()

        # Draw completed slots
        for slot in self.slots:
            pts = np.array(slot["points"], dtype=np.int32)
            cv2.fillPoly(overlay, [pts], (60, 200, 60))
            cv2.polylines(canvas, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
            cx, cy = pts.mean(axis=0).astype(int)
            cv2.putText(
                canvas,
                slot["id"],
                (cx - 18, cy + 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        cv2.addWeighted(overlay, 0.25, canvas, 0.75, 0, canvas)

        # Draw in-progress polygon corners and edges
        for idx, pt in enumerate(self.current_points):
            cv2.circle(canvas, tuple(pt), 5, (0, 220, 255), -1)
            if idx > 0:
                cv2.line(canvas, tuple(self.current_points[idx - 1]), tuple(pt), (0, 220, 255), 2)

        if self.current_points and self.mouse_pos is not None:
            cv2.line(canvas, tuple(self.current_points[-1]), self.mouse_pos, (0, 220, 255), 1)

        # Draw compact HUD bar at top
        hud_lines = [
            f"Next Slot: {self.next_slot_id()} ({len(self.current_points)}/4 corners) | Mapped: {len(self.slots)}",
            "L-Click: 4 Corners/Bay | Z / R-Click: Undo | N: Next Row | R: Reset | S: Save | Q: Quit",
        ]
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 56), (20, 20, 20), -1)
        cv2.putText(canvas, hud_lines[0], (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 180), 1, cv2.LINE_AA)
        cv2.putText(canvas, hud_lines[1], (12, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1, cv2.LINE_AA)

        return canvas

    def run(self, start_row: str = "A") -> None:
        """Run the interactive OpenCV mapping loop."""
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        h, w = self.base_frame.shape[:2]
        scale = min(1280 / max(w, 1), 720 / max(h, 1), 1.0)
        cv2.resizeWindow(WINDOW_NAME, int(w * scale), int(h * scale))
        cv2.setMouseCallback(WINDOW_NAME, self.on_mouse)

        while True:
            cv2.imshow(WINDOW_NAME, self.render())
            key = cv2.waitKey(20) & 0xFF

            if key in (ord("q"), 27):  # q or Esc
                break
            if key in (ord("s"), 13):  # s or Enter
                self.save()
                break
            if key in (ord("u"), ord("z")):
                self.undo()
            elif key == ord("n"):
                self.advance_row()
            elif key == ord("r"):
                self.reset(start_row=start_row)

            # Handle window closed via X button
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break

        cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive 4-corner parking slot polygon mapper.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--video", help="Path to parking lot video (extracts frame 0).")
    group.add_argument("--source", help="Path to reference image or parking lot video.")
    parser.add_argument("--output", default="slots.json", help="Output JSON file path (default: slots.json).")
    parser.add_argument("--row", default="A", help="Starting row letter (default: A).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_path = args.video or args.source
    frame = load_reference_frame(source_path)
    mapper = SlotMapper(frame=frame, output_path=args.output, start_row=args.row)
    mapper.run(start_row=args.row)


if __name__ == "__main__":
    main()
