"""
Streamlit Dashboard for Smart Parking Slot Detection & Alert System.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import importlib
import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

import notifier as _notifier_mod
from dataset_loader import PKLotSpace, load_pklot_folder
from detector import MODE_CROP_CLASSIFIER, ParkingDetector

if not hasattr(_notifier_mod, "NTFY_TOPIC"):
    importlib.reload(_notifier_mod)

from notifier import NTFY_TOPIC, NotificationHandler

DEMO_DATA_DIR = Path("demo_data")
DETECTOR_CACHE_VERSION = "v7_minimal_demo"
NOTIFIER_CACHE_VERSION = "v5_top3_concise"
SPEED_OPTIONS = {"1x": 1, "3x": 3, "5x": 5}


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


def render_title_badge(
    placeholder: st.delta_generator.DeltaGenerator,
    cur_frame: int,
    total_frames: int,
) -> None:
    """Render compact title + live frame badge in the top action bar."""
    placeholder.markdown(
        f"<div style='display:flex;align-items:center;gap:12px;'>"
        f"<span style='font-size:1.35rem;font-weight:700;'>🅿️ Smart Parking Detection</span>"
        f"<span style='padding:3px 10px;border-radius:12px;background:#1e293b;color:#93c5fd;"
        f"font-size:0.82rem;font-weight:600;'>Frame {cur_frame}/{total_frames}</span>"
        f"</div>",
        unsafe_allow_html=True,
    )


def render_metrics(
    metrics_container: st.delta_generator.DeltaGenerator,
    total_slots: int,
    free_slots: list[str],
    occupied_slots: list[str],
    improper_slots: list[str],
    accuracy_pct: float | None,
) -> None:
    """Update compact KPI strip: Total, Free, Occupied, and Accuracy."""
    with metrics_container.container():
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total", total_slots)
        c2.metric("Free", len(free_slots))
        c3.metric("Occupied", len(occupied_slots) + len(improper_slots))
        acc_str = f"{accuracy_pct:.0f}%" if accuracy_pct is not None else "—"
        c4.metric("Accuracy", acc_str)


def render_bay_badges(
    badges_container: st.delta_generator.DeltaGenerator,
    free_slots: list[str],
    occupied_slots: list[str],
    improper_slots: list[str],
) -> None:
    """Render compact color-coded bay status pill grid."""
    with badges_container.container(height=560):
        pills: list[str] = []
        for sid in free_slots:
            pills.append(
                f"<span style='display:inline-block;padding:2px 7px;margin:2px;border-radius:10px;"
                f"background:#14532d;color:#bbf7d0;font-weight:600;font-size:0.74rem;'>🟢 #{sid}</span>"
            )
        for sid in occupied_slots:
            pills.append(
                f"<span style='display:inline-block;padding:2px 7px;margin:2px;border-radius:10px;"
                f"background:#7f1d1d;color:#fecaca;font-weight:600;font-size:0.74rem;'>🔴 #{sid}</span>"
            )
        for sid in improper_slots:
            pills.append(
                f"<span style='display:inline-block;padding:2px 7px;margin:2px;border-radius:10px;"
                f"background:#78350f;color:#fde68a;font-weight:600;font-size:0.74rem;'>🟡 #{sid}</span>"
            )
        if pills:
            st.markdown("".join(pills), unsafe_allow_html=True)
        else:
            st.caption("No parking bays loaded.")


def main() -> None:
    st.set_page_config(
        page_title="Smart Parking Detection",
        page_icon="🅿️",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(
        """
        <style>
        [data-testid="collapsedControl"] { display: none; }
        section[data-testid="stSidebar"] { display: none; }
        [data-testid="stHeader"] { background: transparent; height: 2.5rem; }
        .block-container {
            padding-top: 3.2rem;
            padding-left: 1.5rem;
            padding-right: 1.5rem;
            padding-bottom: 0.5rem;
        }
        [data-testid="stMetricValue"] {
            font-size: 1.5rem;
        }
        div[data-testid="stImage"] img {
            max-height: 82vh;
            width: 100% !important;
            object-fit: contain;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    if "running" not in st.session_state:
        st.session_state.running = False
    if "frame_idx" not in st.session_state:
        st.session_state.frame_idx = 0
    if "phone_alerts_enabled" not in st.session_state:
        st.session_state.phone_alerts_enabled = False

    notifier = get_notifier(NOTIFIER_CACHE_VERSION)
    detector = get_detector(DETECTOR_CACHE_VERSION)
    if not hasattr(detector, "fit_crop_classifier") or not hasattr(notifier, "send_phone_alert"):
        st.cache_resource.clear()
        notifier = get_notifier(NOTIFIER_CACHE_VERSION)
        detector = get_detector(DETECTOR_CACHE_VERSION)

    frames = load_pklot_folder(DEMO_DATA_DIR, max_frames=40)
    if not frames:
        st.error("No `.jpg` + `.xml` pairs found in `./demo_data`.")
        return

    # Self-calibrate HistGradientBoostingClassifier once on first 15 frames (zero leakage)
    train_count = min(15, max(1, len(frames) // 2)) if len(frames) > 1 else 1
    eval_frames = frames[train_count:] if len(frames) > train_count else frames
    total_eval = len(eval_frames)
    dataset_key = f"demo_data:{len(frames)}"

    if detector._clf_dataset_key != dataset_key:
        train_samples: list[tuple[np.ndarray, list[PKLotSpace]]] = []
        for pf in frames[:train_count]:
            img = cv2.imread(str(pf.image_path))
            if img is not None:
                train_samples.append((img, pf.spaces))
        with st.spinner("Initializing ML parking bay classifier..."):
            detector.fit_crop_classifier(train_samples, dataset_key=dataset_key)

    # --- Compact Single-Row Top Action Bar ---
    hdr_cols = st.columns([3.5, 0.9, 0.9, 1.2, 1.2, 1.1], vertical_alignment="center")
    title_placeholder = hdr_cols[0].empty()

    play_label = "⏸ Pause" if st.session_state.running else "▶ Play"
    if hdr_cols[1].button(play_label, use_container_width=True, type="primary"):
        st.session_state.running = not st.session_state.running
        st.rerun()

    if hdr_cols[2].button("↻ Reset", use_container_width=True):
        st.session_state.running = False
        st.session_state.frame_idx = 0
        detector.reset_state()
        notifier.clear_events()
        st.rerun()

    phone_alerts_on = hdr_cols[3].toggle(
        "📱 Phone Alerts",
        value=st.session_state.phone_alerts_enabled,
        key="phone_alerts_enabled",
    )
    send_now_clicked = hdr_cols[4].button("📤 Send Alert Now", use_container_width=True)
    speed_label = hdr_cols[5].selectbox(
        "Speed",
        options=list(SPEED_OPTIONS.keys()),
        index=1,
        label_visibility="collapsed",
    )
    playback_fps = SPEED_OPTIONS[speed_label]

    # --- 72% Left / 28% Right Main Layout ---
    col_feed, col_right = st.columns([2.6, 1], gap="medium")
    with col_feed:
        frame_placeholder = st.empty()
    with col_right:
        metrics_placeholder = st.empty()
        st.markdown("**Bay Status**")
        badges_placeholder = st.empty()

    cur_idx = st.session_state.frame_idx % total_eval
    render_title_badge(title_placeholder, cur_idx + 1, total_eval)

    # Handle manual "Send Alert Now" button using current frame's top 3 nearest free bays
    if send_now_clicked:
        pf_now = eval_frames[cur_idx]
        img_now = cv2.imread(str(pf_now.image_path))
        if img_now is not None:
            res_now = detector.process_frame(img_now, xml_spaces=pf_now.spaces, draw_vehicles=False)
            centroids = {
                s.slot_id: tuple(s.points.mean(axis=0).tolist())
                for s in detector.slot_defs
            }
            top3 = notifier.recommend_nearby_spots(res_now.free_slots, slot_centroids=centroids, top_k=3)
            top3_str = ", ".join(f"#{sid}" for sid in top3) if top3 else "None"
            total_slots = len(detector.slot_defs)
            msg = f"Recommended Nearby Empty Bays: {top3_str} ({len(res_now.free_slots)}/{total_slots} Free)"
            notifier.send_phone_alert(NTFY_TOPIC, "Parking Spot Available!", msg, force=True)
            st.toast(f"Sent to phone · Nearby: {top3_str} ({len(res_now.free_slots)}/{total_slots} Free)", icon="📱")

    # Paused / Idle preview
    if not st.session_state.running:
        pf = eval_frames[cur_idx]
        img = cv2.imread(str(pf.image_path))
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
                slot_centroids = {
                    s.slot_id: tuple(s.points.mean(axis=0).tolist())
                    for s in detector.slot_defs
                }
                alert_msg = notifier.notify_spots_freed(
                    result.newly_freed_slots,
                    len(result.free_slots),
                    total_slots,
                    all_free_ids=result.free_slots,
                    slot_centroids=slot_centroids,
                    send_phone=phone_alerts_on,
                )
                if alert_msg:
                    st.toast(alert_msg, icon="🟢")
            if result.new_improper_slots:
                notifier.notify_improper_parking(result.new_improper_slots)
                st.toast(f"Improper Parking: {', '.join(result.new_improper_slots[:2])}", icon="🚨")

            render_title_badge(title_placeholder, cur_idx + 1, total_eval)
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

            st.session_state.frame_idx += 1
            elapsed = time.perf_counter() - t_start
            if elapsed < frame_delay:
                time.sleep(frame_delay - elapsed)
    except Exception as exc:
        st.error(f"Playback stopped due to error: {exc}")
        st.session_state.running = False


if __name__ == "__main__":
    main()
