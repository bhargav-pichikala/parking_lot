"""
PKLot Dataset Loader & Dual-Format XML Parser.

Supports both original PKLot XML (`<space id="..." occupied="0/1"><contour><point .../>`)
and Roboflow Pascal VOC XML (`<object><name>space-empty|space-occupied</name><bndbox>...`).
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path


@dataclass
class PKLotSpace:
    """Single parking bay extracted from a PKLot/VOC XML annotation."""

    slot_id: str
    points: list[tuple[int, int]]
    occupied_gt: bool | None = None


@dataclass
class PKLotFrame:
    """Paired image and XML annotation frame in a PKLot sequence."""

    image_path: Path
    xml_path: Path
    frame_name: str
    spaces: list[PKLotSpace]


def _natural_sort_key(path: Path) -> list[int | str]:
    """Sort filenames naturally (e.g., frame_2 before frame_10)."""
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", path.name)]


def parse_pklot_xml(xml_source: str | Path | bytes) -> list[PKLotSpace]:
    """
    Parse a PKLot XML or Roboflow Pascal VOC XML file/bytes into PKLotSpace objects.
    """
    if isinstance(xml_source, (bytes, bytearray)):
        root = ET.fromstring(xml_source)
    else:
        tree = ET.parse(str(xml_source))
        root = tree.getroot()

    spaces: list[PKLotSpace] = []

    # 1. Original PKLot format
    for idx, space_el in enumerate(root.findall(".//space"), start=1):
        slot_id = str(space_el.attrib.get("id") or idx)
        occ_attr = space_el.attrib.get("occupied")
        occupied_gt = None if occ_attr is None else (occ_attr.strip() == "1")

        points: list[tuple[int, int]] = []
        contour_el = space_el.find("contour")
        if contour_el is not None:
            for pt_el in contour_el.findall("point"):
                x = pt_el.attrib.get("x")
                y = pt_el.attrib.get("y")
                if x is not None and y is not None:
                    points.append((int(round(float(x))), int(round(float(y)))))

        if len(points) >= 3:
            spaces.append(PKLotSpace(slot_id=slot_id, points=points, occupied_gt=occupied_gt))

    if spaces:
        return spaces

    # 2. Roboflow Pascal VOC format (<object><name>...</name><bndbox>...</bndbox></object>)
    for idx, obj_el in enumerate(root.findall(".//object"), start=1):
        name_text = (obj_el.findtext("name") or "").strip().lower()
        if "occupied" in name_text:
            occupied_gt: bool | None = True
        elif "empty" in name_text or "free" in name_text:
            occupied_gt = False
        else:
            occupied_gt = None

        bndbox = obj_el.find("bndbox")
        if bndbox is None:
            continue

        xmin_t = bndbox.findtext("xmin")
        ymin_t = bndbox.findtext("ymin")
        xmax_t = bndbox.findtext("xmax")
        ymax_t = bndbox.findtext("ymax")
        if None in (xmin_t, ymin_t, xmax_t, ymax_t):
            continue

        xmin = int(round(float(xmin_t)))
        ymin = int(round(float(ymin_t)))
        xmax = int(round(float(xmax_t)))
        ymax = int(round(float(ymax_t)))
        if xmax <= xmin or ymax <= ymin:
            continue

        slot_id = str((obj_el.findtext("id") or "").strip() or idx)
        points = [(xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)]
        spaces.append(PKLotSpace(slot_id=slot_id, points=points, occupied_gt=occupied_gt))

    return spaces


def load_pklot_folder(
    folder_path: str | Path,
    max_frames: int = 100,
) -> list[PKLotFrame]:
    """
    Recursively load `.jpg`/`.jpeg`/`.png` + `.xml` pairs from flat or split
    (e.g., `images/` + `labels/` or `Annotations/`) PKLot/Roboflow folders.
    """
    cleaned = str(folder_path).strip().strip('"').strip("'")
    root = Path(cleaned)
    if not root.exists() or not root.is_dir():
        return []

    image_exts = {".jpg", ".jpeg", ".png"}
    images: list[Path] = []
    xml_by_stem: dict[str, Path] = {}

    for p in root.rglob("*"):
        if not p.is_file():
            continue
        suffix = p.suffix.lower()
        if suffix in image_exts:
            images.append(p)
        elif suffix == ".xml":
            xml_by_stem.setdefault(p.stem, p)

    images.sort(key=_natural_sort_key)

    frames: list[PKLotFrame] = []
    for img_path in images:
        sibling_xml = img_path.with_suffix(".xml")
        xml_path = sibling_xml if sibling_xml.exists() else xml_by_stem.get(img_path.stem)
        if xml_path is None:
            continue
        try:
            spaces = parse_pklot_xml(xml_path)
        except ET.ParseError:
            continue
        if spaces:
            frames.append(
                PKLotFrame(
                    image_path=img_path,
                    xml_path=xml_path,
                    frame_name=img_path.name,
                    spaces=spaces,
                )
            )
            if max_frames > 0 and len(frames) >= max_frames:
                break
    return frames
