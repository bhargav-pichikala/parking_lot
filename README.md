# 🅿️ Smart Parking Slot Detection & Alert System

A real-time, zero-calibration smart parking monitoring dashboard built with **Python**, **OpenCV**, **Scikit-Learn**, and **Streamlit**. The system evaluates overhead CCTV parking frames across 100 monitored parking bays on standard CPU hardware, displays live color-coded bay availability, and sends instant push notifications with nearby empty slot recommendations directly to your phone.

---

## ✨ Key Features

- **Zero-Calibration Bay Mapping:** Automatically parses pre-labeled PKLot XML bay coordinates (`<space>` and `<bndbox>` formats) across 100 parking spaces, eliminating manual bounding-box drawing and false detections in driving lanes.
- **Fast ML Slot Classification:** Extracts per-bay visual features (HSV color histograms, Sobel edge magnitudes, and center-to-border contrast statistics) and classifies slot occupancy in milliseconds using a `HistGradientBoostingClassifier`.
- **Temporal Debouncing:** Applies a 2-frame state debounce filter to prevent false flickering from shadows, lighting changes, or passing vehicles.
- **Instant Mobile Push Notifications (`ntfy.sh`):** Recommends the closest available parking spots (`Nearby: #1, #2, #4`) directly to your smartphone whenever spaces open up, complete with an inline **Phone Alerts ON/OFF** toggle and an on-demand **Send Alert Now** trigger.
- **Full-Width Live Dashboard:** Clean, single-bar theater layout featuring a wide live camera viewport, real-time KPI cards (**Total**, **Free**, **Occupied**, **Accuracy**), full-height **Bay Status** pills, and floating toast notifications.

---

## 🛠️ Tech Stack

- **Dashboard & UI:** Streamlit
- **Computer Vision:** OpenCV (`opencv-python`), NumPy
- **Machine Learning:** Scikit-Learn (`HistGradientBoostingClassifier`)
- **Mobile & Desktop Alerts:** `ntfy.sh` HTTP Push API, Streamlit Toasts (`st.toast()`), `plyer`
- **Dataset:** PKLot (PUCPR camera subset — 100 annotated bays in `.jpg` + `.xml` format)

---

## 📂 Project Structure

```text
├── app.py                 # Main Streamlit dashboard, top action bar & playback loop
├── detector.py            # Per-bay feature extraction, ML classifier & debounce logic
├── dataset_loader.py      # PKLot .jpg + .xml parser & sequential frame loader
├── notifier.py            # Asynchronous ntfy.sh mobile push & toast alert handler
├── demo_data/             # Bundled sample PKLot frames & XML annotations
├── requirements.txt       # Python dependencies
└── README.md              # Project documentation
