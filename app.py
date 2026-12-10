"""
Streamlit Dashboard for Smart Parking Slot Detection & Alert System.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from dataset_loader import PKLotSpace, load_pklot_folder
from detector import MODE_CROP_CLASSIFIER, ParkingDetector
from notifier import NotificationHandler

DEMO_DATA_DIR = Path("demo_data")
DETECTOR_CACHE_VERSION = "v7_minimal_demo"
NOTIFIER_CACHE_VERSION = "v3_multi_freed"


@st.cache_resource
def get_detector(cache_version: str = DETECTOR_CACHE_VERSION) -> ParkingDetector:
    """Load and cache the self-calibrating ML ParkingDetector."""
    _ = cache_version
    return ParkingDetector(inference_mode=MODE_CROP_CLASSIFIER, debounce_frames=2)


@st.cache_resource
def get_notifier(cache_version: str = NOTIFIER_CACHE_VERSION) -> NotificationHandler:
    """Create a single persistent async NotificationHandler."""
    _ = cache_version
    return NotificationHandler()


def render_metrics(
    metrics_container: st.delta_generator.DeltaGenerator,
    total_slots: int,
    free_slots: list[str],
    occupied_slots: list[str],
    improper_slots: list[str],
    accuracy_pct: float | None,
) -> None:
    """Update top KPI cards: Total Bays, Free, Occupied, and Model Accuracy."""
    with metrics_container.container():
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Bays", total_slots)
        c2.metric("Free", len(free_slots))
        c3.metric("Occupied", len(occupied_slots) + len(improper_slots))
        acc_str = f"{accuracy_pct:.1f}%" if accuracy_pct is not None else "—"
        c4.metric("Model Accuracy", acc_str)


def render_bay_badges(
    badges_container: st.delta_generator.DeltaGenerator,
    free_slots: list[str],
    occupied_slots: list[str],
    improper_slots: list[str],
) -> None:
    """Render compact color-coded bay status pill grid."""
    with badges_container.container(height=185):
        pills: list[str] = []
        for sid in free_slots:
            pills.append(
                f"<span style='display:inline-block;padding:2px 8px;margin:2px;border-radius:12px;"
                f"background:#14532d;color:#bbf7d0;font-weight:600;font-size:0.78rem;'>🟢 #{sid}</span>"
            )
        for sid in occupied_slots:
            pills.append(
                f"<span style='display:inline-block;padding:2px 8px;margin:2px;border-radius:12px;"
                f"background:#7f1d1d;color:#fecaca;font-weight:600;font-size:0.78rem;'>🔴 #{sid}</span>"
            )
        for sid in improper_slots:
            pills.append(
                f"<span style='display:inline-block;padding:2px 8px;margin:2px;border-radius:12px;"
                f"background:#78350f;color:#fde68a;font-weight:600;font-size:0.78rem;'>🟡 #{sid}</span>"
            )
        if pills:
            st.markdown("".join(pills), unsafe_allow_html=True)
        else:
            st.caption("No parking bays loaded.")


def render_event_log(
    log_container: st.delta_generator.DeltaGenerator,
    notifier: NotificationHandler,
) -> None:
    """Render the scrollable Live Notification Feed."""
    events = notifier.get_events()
    with log_container.container(height=310):
        if not events:
            st.caption("Alerts appear here automatically whenever a parking bay becomes FREE.")
            return
        for ev in events:
            badge = "🚨" if ev.event_type == "VIOLATION" else "🟢"
            st.markdown(
                f"**{badge} `{ev.timestamp}`** · *{ev.channel} ({ev.status})*  \n{ev.message}"
            )
            st.divider()


def main() -> None:
    st.set_page_config(
        page_title="Smart Parking Slot Detection & Alert System",
        page_icon="🅿️",
        layout="wide",
    )
    st.markdown(
        """
        <style>
        div[data-testid="stImage"] img {
            max-height: 75vh;
            width: auto !important;
            max-width: 100%;
            object-fit: contain;
            margin: 0 auto;
            display: block;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("🅿️ Smart Parking Slot Detection & Alert System")

    if "running" not in st.session_state:
        st.session_state.running = False
    if "frame_idx" not in st.session_state:
        st.session_state.frame_idx = 0

    notifier = get_notifier(NOTIFIER_CACHE_VERSION)
    detector = get_detector(DETECTOR_CACHE_VERSION)
    if not hasattr(detector, "fit_crop_classifier") or not hasattr(notifier, "notify_spots_freed"):
        st.cache_resource.clear()
        notifier = get_notifier(NOTIFIER_CACHE_VERSION)
        detector = get_detector(DETECTOR_CACHE_VERSION)

    # --- Minimal Sidebar ---
    with st.sidebar:
        st.header("Playback Controls")
        col_play, col_pause = st.columns(2)
        if col_play.button("▶ Play", use_container_width=True, type="primary"):
            st.session_state.running = True
        if col_pause.button("⏸ Pause", use_container_width=True):
            st.session_state.running = False

        if st.button("🔄 Reset", use_container_width=True):
            st.session_state.running = False
            st.session_state.frame_idx = 0
            detector.reset_state()
            notifier.clear_events()

        playback_fps = st.slider("Speed (FPS)", min_value=1, max_value=15, value=3, step=1)

    frames = load_pklot_folder(DEMO_DATA_DIR, max_frames=40)
    if not frames:
        st.error("No `.jpg` + `.xml` pairs found in `./demo_data`.")
        return

    # Self-calibrate HistGradientBoostingClassifier once on first 15 frames (zero leakage on held-out frames)
    train_count = min(15, max(1, len(frames) // 2)) if len(frames) > 1 else 1
    eval_frames = frames[train_count:] if len(frames) > train_count else frames
    dataset_key = f"demo_data:{len(frames)}"

    if detector._clf_dataset_key != dataset_key:
        train_samples: list[tuple[np.ndarray, list[PKLotSpace]]] = []
        for pf in frames[:train_count]:
            img = cv2.imread(str(pf.image_path))
            if img is not None:
                train_samples.append((img, pf.spaces))
        with st.spinner("Initializing ML parking bay classifier..."):
            detector.fit_crop_classifier(train_samples, dataset_key=dataset_key)

    # --- Side-by-Side Layout ---
    col_feed, col_right = st.columns([1.45, 1.0])
    with col_feed:
        feed_header = st.empty()
        frame_placeholder = st.empty()
    with col_right:
        metrics_placeholder = st.empty()
        st.subheader("Bay Status")
        badges_placeholder = st.empty()
        st.subheader("Live Notification Feed")
        log_placeholder = st.empty()

    total_eval = len(eval_frames)

    # Paused / Idle preview on current frame
    if not st.session_state.running:
        cur_idx = st.session_state.frame_idx % total_eval
        pf = eval_frames[cur_idx]
        img = cv2.imread(str(pf.image_path))
        feed_header.subheader(f"Live Lot Camera · Frame {cur_idx + 1}/{total_eval}")
        if img is not None:
            result = detector.process_frame(img, xml_spaces=pf.spaces, draw_vehicles=False)
            frame_placeholder.image(cv2.cvtColor(result.annotated_frame, cv2.COLOR_BGR2RGB), channels="RGB")
            render_metrics(
                metrics_placeholder,
                len(detector.slot_defs),
                result.free_slots,
                result.occupied_slots,
                result.improper_slots,
                result.accuracy_pct,
            )
            render_bay_badges(badges_placeholder, result.free_slots, result.occupied_slots, result.improper_slots)
        render_event_log(log_placeholder, notifier)
        return

    # --- Live Playback Loop ---
    frame_delay = 1.0 / max(1, playback_fps)
    try:
        while st.session_state.running:
            t_start = time.perf_counter()
            cur_idx = st.session_state.frame_idx % total_eval
            pf = eval_frames[cur_idx]
            frame = cv2.imread(str(pf.image_path))
            if frame is None:
                st.session_state.frame_idx += 1
                continue

            result = detector.process_frame(frame, xml_spaces=pf.spaces, draw_vehicles=False)
            total_slots = len(detector.slot_defs)

            if result.newly_freed_slots:
                alert_msg = notifier.notify_spots_freed(
                    result.newly_freed_slots,
                    len(result.free_slots),
                    total_slots,
                )
                if alert_msg:
                    st.toast(alert_msg, icon="🟢")
            if result.new_improper_slots:
                notifier.notify_improper_parking(result.new_improper_slots)
                st.toast(f"Improper Parking: {', '.join(result.new_improper_slots)}", icon="🚨")

            feed_header.subheader(f"Live Lot Camera · Frame {cur_idx + 1}/{total_eval}")
            frame_placeholder.image(
                cv2.cvtColor(result.annotated_frame, cv2.COLOR_BGR2RGB),
                channels="RGB",
            )
            render_metrics(
                metrics_placeholder,
                total_slots,
                result.free_slots,
                result.occupied_slots,
                result.improper_slots,
                result.accuracy_pct,
            )
            render_bay_badges(
                badges_placeholder,
                result.free_slots,
                result.occupied_slots,
                result.improper_slots,
            )
            render_event_log(log_placeholder, notifier)

            st.session_state.frame_idx += 1
            elapsed = time.perf_counter() - t_start
            if elapsed < frame_delay:
                time.sleep(frame_delay - elapsed)
    except Exception as exc:
        st.error(f"Playback stopped due to error: {exc}")
        st.session_state.running = False


if __name__ == "__main__":
    main()
