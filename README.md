# Smart Parking Slot Detection & Alert System (PKLot Edition)

An end-to-end computer vision system using **pre-labeled PKLot datasets** (`.jpg` images + matching `.xml` slot polygons) so no manual box drawing or calibration is ever required.

## Project Structure

- `dataset_loader.py` — PKLot `.xml` parser (`<space id="..." occupied="0/1"><contour><point .../>`), chronological folder streamer (`UFPR04`, `UFPR05`, `PUCPR`), online sample downloader, and built-in synthetic PKLot sequence generator (`sample_pklot/`).
- `detector.py` — Dual-mode inference engine with 2-frame temporal debouncing and live XML ground-truth accuracy:
  - **Mode A (`YOLOv8s + Exact XML Polygons`):** Runs `yolov8s.pt` (`imgsz=960`, `conf=0.20`, vehicle classes `[2, 3, 5, 7]`) against exact XML bay polygons + improper parking detection.
  - **Mode B (`Slot Crop Classifier + Ground Truth`):** Perspective-crops each exact XML bay polygon and classifies Empty vs Occupied using OpenCV edge density and texture/color variance.
- `notifier.py` — Non-blocking background thread dispatcher sending Telegram Bot API messages (`.env` or UI inputs) with automatic `plyer` desktop toast fallback (`"Spot #14, #27 are now FREE | Total Free: 18/100"`).
- `app.py` — Side-by-side Streamlit dashboard with PKLot sequence playback (1–15 FPS), live KPI cards & XML accuracy metric, bay status badges, `st.toast()` alerts, and a scrollable Notification Feed.
- `requirements.txt` — Python dependencies.

## Quick Start

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
streamlit run app.py
```

1. On first launch, the app automatically generates a built-in 24-frame PKLot `.jpg` + `.xml` sequence in `sample_pklot/` and runs immediately when you click **▶ Start**.
2. To use a real PKLot dataset folder (`UFPR04`, `UFPR05`, or `PUCPR`), switch **PKLot Source** in the sidebar to **Local PKLot Folder (UFPR/PUCPR)** and enter the folder path, or upload matching `.jpg` + `.xml` pairs directly.
