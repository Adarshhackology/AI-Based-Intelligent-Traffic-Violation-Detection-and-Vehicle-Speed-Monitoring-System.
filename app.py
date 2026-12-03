"""Smart Traffic AI — Multi-Page Streamlit GUI Dashboard."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import cv2
import pandas as pd
import streamlit as st

from challan.emailer import load_email_config, validate_email
from challan.pdf_generator import DEMO_BANNER
from challan.service import ChallanService
from src.database import TrafficDatabase
from src.detector import VehicleDetector
from src.evidence import EvidenceManager
from src.helmet_classifier import HelmetClassifier
from src.ocr import PaddleOCRBackend
from src.plate_detector import PlateDetector
from src.speed_estimator import SpeedEstimator, evaluate_speed_errors
from src.ui_helpers import load_real_metrics, render_calibration_preview
from src.utils import collect_diagnostics, load_config, resolve_path, save_config
from src.video_processor import VideoProcessor, create_synthetic_demo_video

st.set_page_config(
    page_title="Smart Traffic AI — Command GUI",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
.demo-banner {
    background: linear-gradient(90deg, #991b1b, #b45309);
    color: #ffffff;
    padding: 0.65rem 1rem;
    border-radius: 0.5rem;
    font-weight: 600;
    margin-bottom: 1rem;
    font-size: 0.92rem;
}
.status-card {
    background: #111827;
    border: 1px solid #374151;
    border-radius: 0.6rem;
    padding: 0.85rem 1rem;
    margin-bottom: 0.6rem;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

CONFIG_PATH = Path("config.yaml")
cfg = load_config(CONFIG_PATH)
db = TrafficDatabase(cfg.get("database", {}).get("path", "data/smart_traffic.db"))
email_cfg = load_email_config()


@st.cache_data(ttl=30)
def cached_diagnostics() -> dict[str, Any]:
    return collect_diagnostics(CONFIG_PATH)


@st.cache_resource
def get_cached_models(
    vehicle_path: str,
    fallback_vehicle: str,
    helmet_path: str,
    plate_path: str,
    device: str,
    imgsz: int,
    det_conf: float,
    helmet_conf: float,
    plate_conf: float,
    blur_thresh: float,
    min_crop_px: int,
    min_frames: int,
    low_mem: bool,
) -> tuple[VehicleDetector, HelmetClassifier, PlateDetector, PaddleOCRBackend]:
    """Load heavy YOLO and PaddleOCR models once per configuration in Streamlit."""
    tmp_cfg = {
        "models": {
            "vehicle": vehicle_path,
            "fallback_vehicle": fallback_vehicle,
            "helmet": helmet_path,
            "plate": plate_path,
        },
        "runtime": {"device": device, "image_size": imgsz, "low_memory_mode": low_mem},
        "detection": {"confidence": det_conf, "image_size": imgsz},
    }
    return (
        VehicleDetector(tmp_cfg),
        HelmetClassifier(
            model_path=helmet_path,
            confidence_threshold=helmet_conf,
            min_crop_px=min_crop_px,
            blur_threshold=blur_thresh,
            min_smooth_frames=min_frames,
            device=device,
        ),
        PlateDetector(model_path=plate_path, confidence=plate_conf, device=device),
        PaddleOCRBackend(),
    )


diag = cached_diagnostics()

with st.sidebar:
    st.title("🚦 Smart Traffic AI")
    st.caption("Academic Decision-Support Prototype")
    st.divider()
    st.subheader("System Readiness")
    gpu_label = f"CUDA ({diag['gpu_name']})" if diag["cuda_available"] else "CPU fallback"
    st.write(f"**Compute:** {gpu_label}")
    st.write(f"**Low-Memory Mode:** {'ON' if cfg.get('runtime', {}).get('low_memory_mode', True) else 'OFF'}")
    for key in ("vehicle", "helmet", "plate"):
        info = diag.get("models", {}).get(key, {})
        badge = "✅ Ready" if info.get("exists") else "⚠️ Baseline/Missing"
        st.write(f"**{key.title()} Model:** {badge}")
    spd_calibrated = bool(cfg.get("speed", {}).get("enabled") and cfg.get("speed", {}).get("calibrated"))
    st.write(f"**Speed Calibration:** {'✅ Calibrated' if spd_calibrated else '⚠️ Uncalibrated'}")
    st.write(f"**Email Mode:** {'🛡️ DRY_RUN' if email_cfg.dry_run else '✉️ LIVE SMTP'}")
    st.info("Human review is mandatory before any decision. Never auto-issue fines.")

st.title("🚦 Smart Traffic AI")
st.caption(
    f"Compute: {gpu_label} | Low-Memory: {'ON' if cfg.get('runtime', {}).get('low_memory_mode', True) else 'OFF'} | "
    f"Email: {'DRY_RUN' if email_cfg.dry_run else 'LIVE SMTP'}"
)


def _render_overview() -> None:
    st.header("Traffic Monitoring Overview")
    st.markdown(
        '<div class="demo-banner">ACADEMIC PROTOTYPE: Candidate detections require human verification. '
        "Synthetic sample runs are labelled separately from real footage.</div>",
        unsafe_allow_html=True,
    )

    stats = db.summary_stats()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Processed Sources", stats["total_sources"])
    c2.metric("Tracked Objects", stats["total_tracks"])
    c3.metric("Candidate Violations", stats["total_violations"])
    c4.metric("Pending Review", stats["pending_reviews"])

    col_a, col_b = st.columns([1.2, 1])
    with col_a:
        st.subheader("Candidate Violations by Type")
        by_type = stats.get("by_type", {})
        if by_type:
            type_df = pd.DataFrame(
                [{"Violation Type": k, "Count": v} for k, v in by_type.items()]
            )
            st.bar_chart(type_df.set_index("Violation Type"))
        else:
            st.info("No candidate violations recorded yet. Analyze a video in Tab 2.")

    with col_b:
        st.subheader("Module Readiness")
        fallback_name = cfg.get("models", {}).get("fallback_vehicle", "yolo11s.pt")
        st.markdown(
            f"- **Vehicle Detector:** {'✅ Custom (`vehicle_best.pt`)' if diag['models'].get('vehicle', {}).get('exists') else f'🟡 Baseline (`{fallback_name}`)'}\n"
            f"- **Tracking & Rider Assoc.:** ✅ ByteTrack + Geometry\n"
            f"- **Helmet Classifier:** {'✅ Ready' if diag['models'].get('helmet', {}).get('exists') else '⚪ Optional (`helmet_best.pt` missing → `uncertain`)'}\n"
            f"- **Plate Detector:** {'✅ Ready' if diag['models'].get('plate', {}).get('exists') else '⚪ Optional (`plate_best.pt` missing)'}\n"
            f"- **ANPR OCR (PaddleOCR):** {'✅ Ready' if diag.get('paddleocr_available') else '⚪ Optional (not installed)'}\n"
            f"- **Speed Estimation:** {'✅ Calibrated' if cfg.get('speed', {}).get('calibrated') else '⚪ Uncalibrated (`uncalibrated`)'}"
        )
        if diag["warnings"]:
            with st.expander(f"Details ({len(diag['warnings'])} configuration notices)", expanded=False):
                for w in diag["warnings"]:
                    st.caption(f"• {w}")

    st.subheader("Recent Candidate Events")
    recent = db.list_violations(limit=10)
    if recent:
        df = pd.DataFrame(recent)
        df["Data Origin"] = df["is_synthetic"].apply(lambda x: "SYNTHETIC SAMPLE" if x else "Real/Uploaded")
        cols = [
            "id",
            "timestamp",
            "source_name",
            "violation_type",
            "motorcycle_track_id",
            "rider_count",
            "helmet_status",
            "plate_text",
            "speed_kmh",
            "calibration_status",
            "review_status",
            "Data Origin",
        ]
        st.dataframe(df[[c for c in cols if c in df.columns]], width="stretch")
    else:
        st.info("No violation events in database yet.")


def _render_video_analysis() -> None:
    st.header("Video & CCTV/RTSP Stream Analysis")
    mode = st.radio(
        "Input Source",
        ["Upload Video File", "Generate & Run Synthetic Test Video", "CCTV / RTSP / Webcam Stream"],
        horizontal=True,
    )

    col_opt1, col_opt2, col_opt3 = st.columns(3)
    stride = col_opt1.number_input("Frame Stride", min_value=1, max_value=10, value=int(cfg.get("runtime", {}).get("frame_stride", 2)))
    imgsz = col_opt2.selectbox("Inference Image Size", [416, 512, 640], index=1 if int(cfg.get("runtime", {}).get("image_size", 512)) == 512 else 0)
    save_annotated = col_opt3.checkbox("Save Annotated Output Video", value=True)

    run_cfg = load_config(CONFIG_PATH)
    run_cfg.setdefault("runtime", {})["frame_stride"] = int(stride)
    run_cfg["runtime"]["image_size"] = int(imgsz)

    video_source: str | int | None = None
    source_label = "video"
    is_synthetic = False
    max_frames: int | None = None
    temp_file_path: Path | None = None

    if mode == "Upload Video File":
        uploaded = st.file_uploader("Upload traffic video", type=["mp4", "avi", "mov", "mkv"])
        if uploaded is not None:
            suffix = Path(uploaded.name).suffix or ".mp4"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded.getbuffer())
                temp_file_path = Path(tmp.name)
            video_source = str(temp_file_path)
            source_label = uploaded.name
    elif mode == "Generate & Run Synthetic Test Video":
        st.warning("SYNTHETIC TEST DATA: Generated frames test pipeline wiring only and never prove real-world accuracy.")
        num_frames = st.slider("Synthetic Frames", 30, 120, 45, step=15)
        if st.button("Run Synthetic Pipeline Test", type="primary"):
            synth_path = create_synthetic_demo_video(num_frames=num_frames)
            video_source = str(synth_path)
            source_label = synth_path.name
            is_synthetic = True
    else:
        stream_in = st.text_input("RTSP URL or Camera Index (e.g. 0 or rtsp://...)", value="0")
        max_frames = int(st.number_input("Max Frames to Capture (stream safety cap)", min_value=15, max_value=1000, value=90))
        if st.button("Start Stream Capture", type="primary"):
            video_source = int(stream_in) if stream_in.strip().isdigit() else stream_in.strip()
            source_label = f"stream_{stream_in.strip()}"

    should_run = (mode == "Upload Video File" and video_source is not None and st.button("Analyze Uploaded Video", type="primary")) or (
        mode != "Upload Video File" and video_source is not None
    )

    if should_run and video_source is not None:
        progress_bar = st.progress(0.0)
        stats_placeholder = st.empty()
        preview_placeholder = st.empty()

        def on_progress(frac: float, info: dict[str, Any]) -> None:
            progress_bar.progress(min(1.0, max(0.0, frac)))
            stats_placeholder.caption(
                f"Frames read: {info['frames_read']} | Processed: {info['frames_processed']} | "
                f"Measured FPS: {info['fps']} | Candidate events: {info['events']}"
            )

        def on_frame(frame_bgr: Any, frame_idx: int) -> None:
            if frame_idx % max(1, int(stride) * 3) == 1:
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                preview_placeholder.image(rgb, caption=f"Live Annotated Frame #{frame_idx}", width="stretch")

        processor = None
        try:
            with st.spinner("Running frame-by-frame streaming pipeline..."):
                m_cfg = run_cfg.get("models", {})
                r_cfg = run_cfg.get("runtime", {})
                d_cfg = run_cfg.get("detection", {})
                v_cfg = run_cfg.get("verification", {})
                det_m, helm_m, plate_m, ocr_m = get_cached_models(
                    str(m_cfg.get("vehicle", "models/vehicle_best.pt")),
                    str(m_cfg.get("fallback_vehicle", "yolo11s.pt")),
                    str(m_cfg.get("helmet", "models/helmet_best.pt")),
                    str(m_cfg.get("plate", "models/plate_best.pt")),
                    str(r_cfg.get("device", "auto")),
                    int(r_cfg.get("image_size", 512)),
                    float(d_cfg.get("confidence", 0.35)),
                    float(v_cfg.get("helmet_confidence", 0.50)),
                    float(v_cfg.get("plate_confidence", 0.26)),
                    float(v_cfg.get("helmet_blur_threshold", 40.0)),
                    int(v_cfg.get("helmet_min_crop_px", 24)),
                    int(v_cfg.get("minimum_frames", 3)),
                    bool(r_cfg.get("low_memory_mode", True)),
                )
                processor = VideoProcessor(
                    config=run_cfg,
                    detector=det_m,
                    helmet_classifier=helm_m,
                    plate_detector=plate_m,
                    ocr_backend=ocr_m,
                    database=db,
                )
                summary = processor.process_video(
                    video_source,
                    source_name=source_label,
                    max_frames=max_frames,
                    save_annotated_video=save_annotated,
                    is_synthetic=is_synthetic,
                    progress_callback=on_progress,
                    frame_callback=on_frame,
                )
            st.success(
                f"Finished '{summary.source_name}': {summary.frames_processed} frames processed in "
                f"{summary.elapsed_seconds}s ({summary.avg_fps} FPS, Peak RAM: {summary.peak_ram_mb} MB)."
            )
            if summary.warnings:
                with st.expander(f"Module Status & Notices ({len(summary.warnings)})", expanded=False):
                    for w in summary.warnings:
                        st.caption(f"• {w}")
            st.write(f"**Candidate violations logged:** {len(summary.events)}")
            if summary.output_video_path and Path(summary.output_video_path).exists():
                with open(summary.output_video_path, "rb") as vf:
                    st.download_button(
                        "Download Annotated Video (.mp4)",
                        vf.read(),
                        file_name=Path(summary.output_video_path).name,
                        mime="video/mp4",
                    )
        except Exception as exc:
            st.error(f"Processing failed: {exc}")
        finally:
            if processor is not None:
                del processor
                import gc
                gc.collect()
            if temp_file_path and temp_file_path.exists():
                temp_file_path.unlink(missing_ok=True)


def _render_violations() -> None:
    st.header("Violations & Evidence Review")
    f1, f2, f3 = st.columns(3)
    vtype_filter = f1.selectbox("Violation Type", ["ALL", "NO_HELMET", "TRIPLE_RIDING", "OVERSPEED"])
    status_filter = f2.selectbox("Review Status", ["ALL", "PENDING_REVIEW", "APPROVED", "REJECTED", "UNCERTAIN"])
    include_synth = f3.checkbox("Include Synthetic Sample Events", value=True)

    rows = db.list_violations(
        violation_type=vtype_filter,
        review_status=status_filter,
        include_synthetic=include_synth,
    )
    if not rows:
        st.info("No matching violation events found.")
        return

    df = pd.DataFrame(rows)
    df["data_origin"] = df["is_synthetic"].apply(lambda x: "SYNTHETIC" if x else "REAL")
    st.dataframe(df, width="stretch")
    st.download_button(
        "Export Filtered Violations CSV",
        df.to_csv(index=False),
        "smart_traffic_violations.csv",
        "text/csv",
    )

    st.divider()
    st.subheader("Inspect & Review Candidate Event")
    selected_id = st.selectbox("Select Event ID", [r["id"] for r in rows])
    event = db.get_violation(int(selected_id))
    if not event:
        return

    left, right = st.columns([1.2, 1])
    with left:
        ev_path = event.get("evidence_path")
        if ev_path and Path(ev_path).exists():
            st.image(ev_path, caption=f"Evidence Snapshot (Event #{event['id']})", width="stretch")
        else:
            st.warning("Evidence snapshot file not found on disk.")
        if event.get("is_synthetic"):
            st.warning("Origin: SYNTHETIC SAMPLE DATA")

    with right:
        st.json(
            {
                "id": event["id"],
                "timestamp": event["timestamp"],
                "violation_type": event["violation_type"],
                "motorcycle_track_id": event["motorcycle_track_id"],
                "rider_count": event["rider_count"],
                "helmet_status": event["helmet_status"],
                "plate_text": event["plate_text"] or "unverified",
                "ocr_confidence": event["ocr_confidence"],
                "speed_kmh": event["speed_kmh"],
                "calibration_status": event["calibration_status"],
                "model_confidence": event["model_confidence"],
                "review_status": event["review_status"],
            }
        )
        reviewer = st.text_input("Reviewer Name", value=event.get("reviewed_by") or "Operator")
        confirmed_plate = st.text_input(
            "Confirmed Plate Text (optional override after visual inspection)",
            value=event.get("plate_text") or "",
        )
        notes = st.text_area("Reviewer Notes", value=event.get("notes") or "")

        b1, b2, b3, b4 = st.columns(4)
        if b1.button("✅ Approve", type="primary"):
            db.update_violation_review(
                event["id"],
                "APPROVED",
                reviewer,
                notes,
                confirmed_plate=confirmed_plate.strip() or None,
            )
            st.rerun()
        if b2.button("❌ Reject"):
            db.update_violation_review(event["id"], "REJECTED", reviewer, notes)
            st.rerun()
        if b3.button("❓ Uncertain"):
            db.update_violation_review(event["id"], "UNCERTAIN", reviewer, notes)
            st.rerun()
        if b4.button("🗑️ Delete"):
            EvidenceManager(cfg.get("evidence", {}).get("directory", "evidence/")).delete_evidence_file(
                event.get("evidence_path")
            )
            db.delete_violation(event["id"])
            st.rerun()


def _render_challan() -> None:
    st.header("Provisional e-Challan Review & Notification")
    st.markdown(f'<div class="demo-banner">{DEMO_BANNER}</div>', unsafe_allow_html=True)

    if email_cfg.dry_run:
        st.info("DRY_RUN=true is active. No external emails will be sent; deliveries are logged as DRY_RUN.")
    else:
        st.warning("LIVE SMTP MODE is active (DRY_RUN=false). Double-check recipient email before clicking Send.")

    rows = db.list_violations(include_synthetic=True)
    if not rows:
        st.info("No candidate events available yet.")
        return

    sel_id = st.selectbox(
        "Select Candidate Event for Challan Review",
        [r["id"] for r in rows],
        format_func=lambda vid: next(
            (f"#{r['id']} | {r['violation_type']} | {r['review_status']} | Plate: {r['plate_text'] or 'unverified'}" for r in rows if r["id"] == vid),
            str(vid),
        ),
    )
    event = db.get_violation(int(sel_id))
    if not event:
        return

    ctx = db.get_related_bike_context(event.get("source_id"), event.get("motorcycle_track_id"))
    co_violations = ctx.get("co_violations") or [event["violation_type"]]
    if event.get("helmet_status") == "no_helmet" and "NO_HELMET" not in co_violations:
        co_violations.append("NO_HELMET")
    combined_label = " + ".join(co_violations)
    ocr_hint = ctx.get("best_ocr_hint")

    c_left, c_right = st.columns([1, 1.1])
    with c_left:
        if event.get("evidence_path") and Path(event["evidence_path"]).exists():
            st.image(event["evidence_path"], caption="Evidence Snapshot", width="stretch")
        st.write(f"**Current Review Status:** `{event['review_status']}`")
        st.write(f"**Detected Violations (Same Bike):** `{combined_label}` | **Riders:** `{event.get('rider_count', 0)}` | **Helmet:** `{event.get('helmet_status', 'uncertain')}`")
        if not event.get("plate_text") and ocr_hint:
            st.caption(
                f"Unverified OCR hint for this bike: `{ocr_hint['normalized_text']}` "
                f"(conf: {ocr_hint['confidence']:.2f}, valid Indian format: {bool(ocr_hint['is_valid_format'])}). "
                "Verify visually on the snapshot before entering below."
            )
        reviewer = st.text_input("Challan Reviewer", value=event.get("reviewed_by") or "Operator")
        plate_override = st.text_input("Reviewed Plate Text", value=event.get("plate_text") or "")
        default_notes = event.get("notes") or ""
        if "NO_HELMET" in co_violations and "NO_HELMET" not in default_notes.upper() and "no-helmet" not in default_notes.lower():
            default_notes = f"{default_notes} [Also observed: NO_HELMET]".strip()
        r_notes = st.text_area("Review Notes", value=default_notes)
        rc1, rc2, rc3 = st.columns(3)
        if rc1.button("Approve Event", type="primary"):
            db.update_violation_review(
                event["id"],
                "APPROVED",
                reviewer,
                r_notes,
                confirmed_plate=plate_override.strip() or None,
            )
            st.rerun()
        if rc2.button("Reject Event"):
            db.update_violation_review(event["id"], "REJECTED", reviewer, r_notes)
            st.rerun()
        if rc3.button("Mark Uncertain"):
            db.update_violation_review(event["id"], "UNCERTAIN", reviewer, r_notes)
            st.rerun()

    with c_right:
        st.subheader("Prepare & Dispatch Provisional Notice")
        recipient = st.text_input("Authorized Recipient Email (test/consenting user only)", placeholder="operator@example.com")
        confirm_recipient = st.checkbox("I confirm this email address belongs to an authorized test recipient.")
        service = ChallanService(db, cfg, email_cfg)

        can_prepare = event["review_status"] == "APPROVED" and validate_email(recipient) and confirm_recipient
        if event["review_status"] != "APPROVED":
            st.warning("Approve the event on the left before generating or sending a provisional challan.")

        include_co = st.checkbox(
            f"Include all co-occurring violations on notice ({combined_label})",
            value=True,
        )
        if st.button("1. Generate Provisional PDF", disabled=not can_prepare):
            rec = service.prepare_provisional_challan(
                violation_id=event["id"],
                recipient_email=recipient.strip(),
                confirmed_plate=plate_override.strip() or None,
                combined_violation_label=combined_label if include_co else None,
            )
            st.success(f"Generated provisional PDF `{rec['reference_id']}`")
            st.rerun()

        event_challans = db.list_challans(violation_id=event["id"])
        if event_challans:
            latest = event_challans[0]
            st.write(f"**Latest Reference:** `{latest['reference_id']}` (`{latest['email_status']}`)")
            pdf_p = Path(str(latest.get("pdf_path") or ""))
            if pdf_p.exists():
                st.download_button(
                    "Download Provisional PDF",
                    pdf_p.read_bytes(),
                    file_name=pdf_p.name,
                    mime="application/pdf",
                )
            final_confirm = st.checkbox("Final Confirmation: Send this provisional DEMO notice now")
            allow_resend = False
            if latest["email_status"] == "SENT":
                allow_resend = st.checkbox("Confirm Resend (this reference was already SENT)")
            send_disabled = not (
                event["review_status"] == "APPROVED"
                and final_confirm
                and (latest["email_status"] != "SENT" or allow_resend)
            )
            if st.button("2. Send Provisional Email", type="primary", disabled=send_disabled):
                updated = service.dispatch_challan(
                    reference_id=latest["reference_id"],
                    operator_confirmed=final_confirm,
                    allow_resend=allow_resend,
                )
                st.info(f"Dispatch result: {updated['email_status']} (Error: {updated.get('send_error') or 'None'})")
                st.rerun()

    st.divider()
    st.subheader("Challan Audit History")
    all_challans = db.list_challans()
    if all_challans:
        st.dataframe(pd.DataFrame(all_challans), width="stretch")
    else:
        st.info("No provisional challans generated yet.")


def _render_speed_calibration() -> None:
    st.header("Speed Estimation & Interactive Camera Calibration")
    spd_cfg = cfg.get("speed", {})
    is_cal = bool(spd_cfg.get("enabled") and spd_cfg.get("calibrated"))

    if is_cal:
        st.success(f"Camera Calibration Active | Speed Limit: {spd_cfg.get('speed_limit_kmh', 50)} km/h")
    else:
        st.warning(
            "Camera is UNCALIBRATED. Speed estimation works on stationary roadside cameras after measuring 4 road-plane points; "
            "moving/chase-camera videos cannot be calibrated with static homography."
        )

    col_l, col_r = st.columns([1.1, 1])
    with col_l:
        st.subheader("4-Point Road-Plane Homography Setup")
        ref_source = st.radio("Reference Frame Source", ["Upload Image (JPG/PNG)", "Capture Frame from Local Sample Video"], horizontal=True)
        ref_img_file = None
        captured_frame = None
        if ref_source == "Upload Image (JPG/PNG)":
            ref_img_file = st.file_uploader("Upload reference frame from fixed camera (JPG/PNG)", type=["jpg", "jpeg", "png"])
        else:
            sample_videos = sorted(resolve_path("data/samples").glob("*.mp4"))
            if sample_videos:
                chosen_vid = st.selectbox("Select video", [v.name for v in sample_videos])
                vid_p = resolve_path("data/samples") / chosen_vid
                cap_tmp = cv2.VideoCapture(str(vid_p))
                total_f = max(1, int(cap_tmp.get(cv2.CAP_PROP_FRAME_COUNT) or 1))
                frame_idx = st.slider("Frame Index", 0, total_f - 1, min(10, total_f - 1))
                cap_tmp.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ok_f, raw_f = cap_tmp.read()
                cap_tmp.release()
                if ok_f and raw_f is not None:
                    captured_frame = raw_f
            else:
                st.info("No local videos in `data/samples/` yet.")

        default_img_pts = spd_cfg.get("image_points") or [[100, 300], [500, 300], [580, 460], [40, 460]]
        default_world_pts = spd_cfg.get("world_points") or [[0.0, 0.0], [3.5, 0.0], [3.5, 10.0], [0.0, 10.0]]

        img_pts, world_pts = [], []
        for idx in range(4):
            p_col1, p_col2, p_col3, p_col4 = st.columns(4)
            ix = p_col1.number_input(f"P{idx+1} X (px)", value=float(default_img_pts[idx][0]), key=f"ix_{idx}")
            iy = p_col2.number_input(f"P{idx+1} Y (px)", value=float(default_img_pts[idx][1]), key=f"iy_{idx}")
            wx = p_col3.number_input(f"W{idx+1} X (m)", value=float(default_world_pts[idx][0]), key=f"wx_{idx}")
            wy = p_col4.number_input(f"W{idx+1} Y (m)", value=float(default_world_pts[idx][1]), key=f"wy_{idx}")
            img_pts.append([ix, iy])
            world_pts.append([wx, wy])

        speed_limit = st.number_input("Speed Limit (km/h)", min_value=10.0, max_value=150.0, value=float(spd_cfg.get("speed_limit_kmh", 50.0)))
        mark_cal = st.checkbox("Enable & Mark Camera Calibrated (only after measuring real-world points!)", value=is_cal)

        if st.button("Save Calibration to config.yaml", type="primary"):
            cfg["speed"]["image_points"] = img_pts
            cfg["speed"]["world_points"] = world_pts
            cfg["speed"]["speed_limit_kmh"] = float(speed_limit)
            cfg["speed"]["enabled"] = bool(mark_cal)
            cfg["speed"]["calibrated"] = bool(mark_cal)
            save_config(cfg, CONFIG_PATH)
            st.success("Saved calibration configuration.")
            st.rerun()

    with col_r:
        st.subheader("Calibration Geometry Preview")
        if captured_frame is not None:
            preview = render_calibration_preview(captured_frame, img_pts)
            st.image(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB), caption="Road-Plane Homography Quadrilateral (Captured Video Frame)", width="stretch")
        elif ref_img_file is not None:
            import numpy as np

            arr = np.frombuffer(ref_img_file.read(), dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is not None:
                preview = render_calibration_preview(frame, img_pts)
                st.image(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB), caption="Road-Plane Homography Quadrilateral", width="stretch")
        else:
            import numpy as np

            blank = np.full((500, 660, 3), 30, dtype=np.uint8)
            preview = render_calibration_preview(blank, img_pts)
            st.image(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB), caption="Preview Canvas (upload or capture a frame to align)", width="stretch")

    st.divider()
    st.subheader("Ground-Truth Speed Validation (MAE / RMSE)")
    gt_str = st.text_input("Measured Ground-Truth Speeds (comma-separated km/h)", placeholder="42.0, 51.5, 60.2")
    pred_str = st.text_input("Estimated Speeds (comma-separated km/h)", placeholder="43.1, 49.8, 58.9")
    if st.button("Compute Validation Error"):
        try:
            gt = [float(x.strip()) for x in gt_str.split(",") if x.strip()]
            pr = [float(x.strip()) for x in pred_str.split(",") if x.strip()]
            if len(gt) != len(pr) or not gt:
                st.error("Provide equal non-empty lists of speeds.")
            else:
                st.json(evaluate_speed_errors(gt, pr))
        except ValueError as exc:
            st.error(f"Invalid numeric input: {exc}")

    st.subheader("Recorded Speed Measurements")
    spd_rows = db.list_speed_measurements()
    if spd_rows:
        st.dataframe(pd.DataFrame(spd_rows), width="stretch")
    else:
        st.info("No speed measurements recorded yet.")


def _render_model_performance() -> None:
    st.header("Model Performance & Local Hardware Benchmarks")
    st.info("This view displays only real training/evaluation files found in `models/metrics/` and actual local video runs. No synthetic or placeholder accuracy numbers are shown.")

    metrics = load_real_metrics(cfg.get("models", {}).get("metrics_dir", "models/metrics"))
    if metrics:
        for name, data in metrics.items():
            st.subheader(f"Metrics Artifact: {name}")
            st.json(data)
    else:
        st.warning("No evaluation JSON files found in `models/metrics/`. Run the Colab training & evaluation notebooks (02–05) and place exported metrics JSONs there.")

    st.subheader("Local Inference Benchmark Runs (SQLite `model_runs`)")
    runs = db.list_model_runs()
    if runs:
        st.dataframe(pd.DataFrame(runs), width="stretch")
    else:
        st.info("No local inference benchmark runs logged yet.")


def _render_settings() -> None:
    st.header("Settings, Low-Memory Tuning & System Diagnostics")
    with st.form("settings_form"):
        c1, c2 = st.columns(2)
        vehicle_w = c1.text_input("Vehicle Weights Path", value=cfg["models"]["vehicle"])
        helmet_w = c1.text_input("Helmet Weights Path", value=cfg["models"]["helmet"])
        plate_w = c1.text_input("Plate Weights Path", value=cfg["models"]["plate"])
        device = c1.selectbox("Compute Device", ["auto", "cuda:0", "cpu"], index=["auto", "cuda:0", "cpu"].index(cfg["runtime"].get("device", "auto")))
        low_mem = c1.checkbox("Low-Memory Mode (GTX 1650 / 8 GB RAM)", value=bool(cfg["runtime"].get("low_memory_mode", True)))

        det_conf = c2.slider("Detection Confidence", 0.1, 0.9, float(cfg["detection"].get("confidence", 0.35)), 0.05)
        helmet_conf = c2.slider("Helmet Confidence Threshold", 0.5, 0.98, float(cfg["verification"].get("helmet_confidence", 0.80)), 0.02)
        triple_frames = c2.number_input("Triple Riding Min Frames", 1, 30, int(cfg["verification"].get("triple_riding_frames", 5)))
        retention_days = c2.number_input("Evidence Retention (days)", 1, 365, int(cfg["evidence"].get("retention_days", 30)))
        save_clips = c2.checkbox("Save Violation Video Clips", value=bool(cfg["evidence"].get("save_video_clips", False)))

        if st.form_submit_button("Save Settings", type="primary"):
            cfg["models"]["vehicle"] = vehicle_w
            cfg["models"]["helmet"] = helmet_w
            cfg["models"]["plate"] = plate_w
            cfg["runtime"]["device"] = device
            cfg["runtime"]["low_memory_mode"] = low_mem
            cfg["detection"]["confidence"] = float(det_conf)
            cfg["verification"]["helmet_confidence"] = float(helmet_conf)
            cfg["verification"]["triple_riding_frames"] = int(triple_frames)
            cfg["evidence"]["retention_days"] = int(retention_days)
            cfg["evidence"]["save_video_clips"] = save_clips
            save_config(cfg, CONFIG_PATH)
            st.cache_data.clear()
            st.success("Configuration saved to config.yaml.")

    col_d1, col_d2 = st.columns(2)
    with col_d1:
        if st.button("Purge Expired Evidence Now"):
            removed_files = EvidenceManager(cfg["evidence"]["directory"], retention_days=int(cfg["evidence"]["retention_days"])).purge_old_evidence()
            removed_rows = db.purge_old_violations(int(cfg["evidence"]["retention_days"]))
            st.info(f"Removed {removed_files} expired evidence file(s) and {removed_rows} expired DB row(s).")
    with col_d2:
        if st.button("Refresh Diagnostics"):
            st.cache_data.clear()
            st.rerun()

    st.subheader("Environment & Hardware Diagnostics")
    st.json(diag)


tabs = st.tabs(
    [
        "1. Overview",
        "2. Video & Stream Analysis",
        "3. Violations & Evidence",
        "4. e-Challan Review",
        "5. Speed & Calibration",
        "6. Model Performance",
        "7. Settings & Diagnostics",
    ]
)
with tabs[0]:
    _render_overview()
with tabs[1]:
    _render_video_analysis()
with tabs[2]:
    _render_violations()
with tabs[3]:
    _render_challan()
with tabs[4]:
    _render_speed_calibration()
with tabs[5]:
    _render_model_performance()
with tabs[6]:
    _render_settings()
