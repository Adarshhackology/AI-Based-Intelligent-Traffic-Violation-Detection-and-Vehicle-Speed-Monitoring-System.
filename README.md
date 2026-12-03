# Smart Traffic AI: AI-Powered Intelligent Traffic Violation Detection & Vehicle Speed Monitoring System

An MCA-level computer vision, multi-object tracking, ANPR, calibrated speed estimation, and human-reviewed decision-support system built with **Python 3.10–3.12, PyTorch, Ultralytics YOLO11, ByteTrack, OpenCV, PaddleOCR, SQLite, ReportLab, Tkinter Desktop GUI, and Streamlit**.

> **Academic & Legal Boundary:** This project is an academic decision-support prototype—**not** an official government enforcement or e-Challan platform. All detections (`NO_HELMET`, `TRIPLE_RIDING`, `OVERSPEED`) are **candidate events** requiring human operator review (`PENDING_REVIEW`). Generated challan PDFs and emails carry a prominent `DEMO / PROVISIONAL — NOT AN OFFICIAL GOVERNMENT CHALLAN` banner, include no fine demands or payment/UPI links, never look up vehicle owners, and default to `DRY_RUN=true`.

> **Also see:** [PROJECT_COMPLETE_GUIDE.md](PROJECT_COMPLETE_GUIDE.md) for quick reference notes.

---

## 1. Objectives & Implemented Capabilities

1. **Multi-Class Detection**: Detect `person`, `motorcycle`, `bicycle`, `car`, `bus`, and `truck` with configurable `class_aliases` in `config.yaml` (never assuming fixed class IDs).
2. **Persistent Tracking**: Track vehicles and pedestrians across frames with Ultralytics **ByteTrack**, exponential foot-point smoothing, and stale track pruning.
3. **Rider-to-Motorcycle Association + Occluded 3-Rider Recovery**: Match people to motorcycles using horizontal proximity, lower-torso/hip overlap, bounding-box IoU, ambiguity discounting, temporal consistency, and a **zoomed secondary ROI person pass** (`iou=0.75`) to recover overlapping riders in head-on views.
4. **Helmet Verification with Abstention**: Support both YOLO classification (`probs`) and YOLO detection (`boxes`) helmet models; enforce minimum crop size (`24 px`), Laplacian blur checks, confidence thresholds, and multi-frame smoothing—returning `uncertain` whenever evidence is insufficient.
5. **Triple-Riding Detection**: Flag `TRIPLE_RIDING` when `>= 3` riders are consistently associated over multiple frames (`triple_riding_frames`).
6. **Indian Number Plate Detection & OCR**: Localize plates inside each tracked vehicle's rear/front ROI (`imgsz=480`), upscale (`>= 160 px`) with CLAHE + unsharp sharpening, run `PaddleOCR` (`0°` fast path with `±5°` fallback), normalize Indian registration strings, vote across frames, and backfill earlier `PENDING_REVIEW` violations on the same track.
7. **Fixed-Camera Speed Estimation**: Compute road-plane homography (`cv2.findHomography`) from 4 measured image-to-metre correspondences (`speed_kmh = distance_metres / elapsed_seconds * 3.6`), rejecting invalid timestamps and tracking jumps. Strictly reports `uncalibrated` until calibrated on a stationary camera.
8. **Multi-Frame Violation Engine & Deduplication**: Verify `NO_HELMET`, `TRIPLE_RIDING`, and `OVERSPEED` streaks over configurable frames with cooldown deduplication (`dedup_cooldown_seconds`).
9. **Evidence & SQLite Persistence**: Store annotated JPEG snapshots, optional short clips, retention cleanup, and full relational logs across 8 SQLite tables.
10. **Dual GUI Interfaces**: A **7-Page Streamlit Web Dashboard** (`app.py`) and a **4-Tab Native Windows Desktop GUI** (`gui_app.py`).
11. **Provisional Demo e-Challan Module (`challan/`)**: Human-gated `APPROVED` review workflow, provisional PDF notice generation, recipient confirmation, duplicate-send guard, and `DRY_RUN=true` SMTP delivery with secret sanitization.

---

## 2. Technology Stack

| Layer | Technologies Used |
|---|---|
| Language & Runtime | Python 3.10–3.12 (tested on Python 3.12.5, Windows 11 + NVIDIA GTX 1650 CUDA 12.4) |
| Deep Learning & Vision | PyTorch (`2.6.0+cu124` / CPU fallback), Ultralytics YOLO11 (`yolo11s.pt`, `yolo11n.pt`), OpenCV (`4.11+` / `5.1+`) |
| Multi-Object Tracking | Ultralytics ByteTrack (`bytetrack.yaml` + `lap`) |
| Helmet & Plate Models | `sharathhhhh/safetyHelmet-detection-yolov8` (Apache-2.0) & `morsetechlab/yolov11-license-plate-detection` (`v1s`, AGPL-3.0) |
| ANPR OCR | PaddleOCR (`2.10.0`) + PaddlePaddle (`3.0.0`) behind replaceable `BaseOCR` interface |
| GUI & Visualization | Streamlit (`app.py`), Tkinter + Pillow (`gui_app.py`), ReportLab (PDFs with Pillow fallback) |
| Data, Config & Testing | SQLite, Pandas, NumPy, PyYAML, python-dotenv, truststore, psutil, pytest |

---

## 3. Repository Structure & Folder-by-Folder Explanation

```text
smart-traffic-ai/
├── README.md                       # Master documentation (setup, folders, architecture, metrics)
├── PROJECT_COMPLETE_GUIDE.md       # Extended architectural reference & quick-start guide
├── config.yaml                     # Central configuration (models, thresholds, low-memory runtime, speed, DB)
├── requirements.txt                # Full dependency list (CUDA/CPU PyTorch, Ultralytics, PaddleOCR, GUI, tests)
├── requirements-cpu.txt            # Lightweight CPU-only dependency list (without PaddleOCR)
├── .env.example                    # Template for SMTP / DRY_RUN=true e-Challan settings (never commit .env)
├── .gitignore                      # Excludes .env, .venv/, *.db, raw datasets, evidence/*.jpg, exports/*.mp4
├── app.py                          # 7-page Streamlit Web GUI dashboard
├── gui_app.py                      # Native Windows Desktop GUI (Tkinter) with live video canvas & launcher
├── diagnose.py                     # CLI diagnostic tool (Python, PyTorch, CUDA, GPU, OpenCV, weights)
├── setup_windows.bat               # Windows .venv & CUDA/CPU dependency installer
├── run_app.bat                     # One-click Windows launcher for Streamlit GUI (auto-runs setup if needed)
├── run_gui.bat                     # One-click Windows launcher for Desktop GUI (auto-runs setup if needed)
├── run.sh                          # One-click Linux/macOS launcher for Streamlit GUI
├── yolo11n.pt                      # Bundled Ultralytics YOLO11n baseline weights (5.35 MB)
├── yolo11s.pt                      # Bundled Ultralytics YOLO11s baseline weights (18.42 MB)
├── src/                            # Core computer-vision, tracking, speed, violation & DB engine
├── challan/                        # Provisional academic e-Challan PDF generator & SMTP email service
├── notebooks/                      # Ordered Google Colab / Kaggle dataset prep & training notebooks (00–05)
├── models/                         # Local model weights and real held-out evaluation metrics JSONs
├── data/                           # Datasets, YAML configs, and local sample videos
├── evidence/                       # Saved annotated violation JPEG snapshots & optional short clips
├── exports/                        # Annotated output MP4 videos and provisional challan PDFs
├── tests/                          # Automated pytest unit & integration test suite (20 tests)
└── docs/                           # Dataset licences, training, camera calibration & report outline docs
```

### Detailed Folder & File Breakdown

#### `src/` — Core Computer Vision, Rules & Persistence Engine
| File | Responsibility |
|---|---|
| `src/__init__.py` | Package version metadata. |
| `src/utils.py` | Loads/saves `config.yaml`, injects Windows OS TLS trust (`truststore`), resolves `auto`/`cuda:0`/`cpu` devices with CPU fallback warnings, measures process RAM (`psutil`), and runs `collect_diagnostics()`. |
| `src/detector.py` | `VehicleDetector` wrapping Ultralytics YOLO11 + ByteTrack, dynamic `class_aliases` normalization, and `detect_people_in_motorcycle_roi()` for occluded 3-rider recovery. |
| `src/tracker.py` | `TrackManager` & `TrackState` maintaining bounded per-ID history, exponential foot-point smoothing, and stale track expiration. |
| `src/rider_association.py` | `RiderAssociator` scoring person-to-motorcycle overlap (horizontal ratio, lower-torso/hip Y-position, IoU, ambiguity penalty) and requiring multi-frame consistency (`"confirmed"` vs `"unknown"`). |
| `src/helmet_classifier.py` | `HelmetClassifier` supporting both classification (`probs`) and detection (`boxes`) weights, head-crop extraction, size/Laplacian-blur gating, temporal smoothing, and confidence abstention (`"uncertain"`). |
| `src/plate_detector.py` | `PlateDetector` cropping padded lower/rear/front vehicle ROIs (`imgsz=480`) to localize plates per tracked vehicle (disables cleanly with warning if weights are missing). |
| `src/ocr.py` | Replaceable `BaseOCR` interface, `PaddleOCRBackend` (160 px upscale, CLAHE + sharpening, `0°` fast path with `±5°` fallback), Indian plate regex normalization (`normalize_indian_plate`), `PlateVoter` confidence-weighted voting, and CER / exact-match evaluation helpers. |
| `src/speed_estimator.py` | `SpeedEstimator` implementing 4-point road-plane homography (`cv2.findHomography`), invalid timestamp & jump/ID-switch rejection, `"uncalibrated"` enforcement, and `evaluate_speed_errors()` (MAE/RMSE). |
| `src/violation_engine.py` | `ViolationEngine` verifying `NO_HELMET`, `TRIPLE_RIDING`, and `OVERSPEED` over consecutive frames, suppressing duplicates within cooldown, annotating co-occurring violations, and marking all events `PENDING_REVIEW`. |
| `src/evidence.py` | `EvidenceManager` saving bannered JPEG snapshots, optional ring-buffered MP4 clips, individual file deletion, and retention cleanup (`purge_old_evidence`). |
| `src/database.py` | `TrafficDatabase` managing 8 SQLite tables (`sources`, `tracks`, `detections`, `violations`, `ocr_reads`, `speed_measurements`, `model_runs`, `challans`), review updates, `backfill_violation_plate()`, and `get_related_bike_context()`. |
| `src/video_processor.py` | `VideoProcessor` frame-by-frame streaming orchestrator (never caches entire video in RAM; runs periodic `gc.collect()` and `torch.cuda.empty_cache()` in low-memory mode) + `create_synthetic_demo_video()` labelled `SYNTHETIC TEST DATA ONLY`. |
| `src/ui_helpers.py` | Draws numbered calibration quadrilaterals (`render_calibration_preview`) and loads real metric JSONs from `models/metrics/` (`load_real_metrics`). |

#### `challan/` — Provisional e-Challan PDF & Notification Module
| File | Responsibility |
|---|---|
| `challan/__init__.py` | Exports public challan workflow APIs and `DEMO_BANNER`. |
| `challan/pdf_generator.py` | Builds provisional PDFs (`reportlab` with pure-Pillow fallback) stamped with `DEMO / PROVISIONAL — NOT AN OFFICIAL GOVERNMENT CHALLAN`, evidence snapshot, confirmed plate (only if reviewed), calibrated speed (only if calibrated), and disclaimer. |
| `challan/emailer.py` | Loads `.env` (`DRY_RUN=true` default), validates recipient email, builds payment-free notice emails, sends via SMTP STARTTLS, and sanitizes any credentials from `send_error`. |
| `challan/service.py` | `ChallanService` enforcing human `APPROVED` status before PDF generation, explicit operator send confirmation, and duplicate-send protection requiring explicit resend confirmation. |

#### `notebooks/` — Ordered Colab / Kaggle Training & Evaluation Pipeline
Run in strict numerical order on a GPU runtime:
1. `00_pipeline_index.ipynb` — Pipeline index and Python/CUDA check.
2. `01_dataset_download_prepare.ipynb` — User-supplied Roboflow/Kaggle/manual ZIP ingestion, leakage-free splitting, YOLO label validation, and `dataset_manifest.json` generation.
3. `02_train_vehicle_rider_yolo11.ipynb` — Trains `YOLO11n` on harmonized vehicle/person classes and compares vs baseline on held-out test set → `models/vehicle_best.pt`.
4. `03_train_helmet_classifier.ipynb` — Trains `YOLO11n-cls` on head crops (`helmet` / `no_helmet`) → `models/helmet_best.pt`.
5. `04_train_plate_detector_and_ocr.ipynb` — Trains `YOLO11n` on `number_plate` boxes (`models/plate_best.pt`) and evaluates `PaddleOCRBackend` (Exact-Match & CER).
6. `05_tracking_speed_integration.ipynb` — Verifies synthetic pipeline integration and speed MAE/RMSE validation.

#### `models/` & `models/metrics/` — Weights & Measured Evaluations
- `models/helmet_best.pt` (`5.96 MB`): Bundled open Apache-2.0 helmet detector (`sharathhhhh/safetyHelmet-detection-yolov8`).
- `models/plate_best.pt` (`18.29 MB`): Bundled open AGPL-3.0 YOLO11s plate detector (`morsetechlab/yolov11-license-plate-detection`, `v1s`).
- `models/README.md`: Weight placement, licensing, and Git LFS/release guidance.
- `models/metrics/`: Holds real evaluation JSONs (`helmet_metrics.json`, `plate_metrics.json`, `ocr_metrics.json`) loaded by **Tab 6 (`6. Model Performance`)**.

#### `data/` — Datasets, Configs & Samples
- `data/datasets/vehicle.yaml`: Example Ultralytics dataset YAML (`person`, `motorcycle`, `bicycle`, `car`, `bus`, `truck`).
- `data/raw/`: Local staging folder for raw downloaded archives (contents git-ignored).
- `data/prepared/`: Harmonized YOLO/classification evaluation splits and manifests (contents git-ignored).
- `data/samples/`: Local sample or synthetic test clips (`.mp4` files git-ignored).

#### `evidence/` & `exports/` — Runtime Outputs
- `evidence/`: Annotated JPEG violation snapshots and optional short MP4 clips (media git-ignored).
- `exports/`: Annotated output MP4 videos (`exports/annotated_*.mp4`) and generated provisional PDF notices (`exports/challans/*.pdf`) (media git-ignored).

#### `tests/` — Automated Test Suite (20 Pytest Cases)
| Test File | Coverage |
|---|---|
| `tests/conftest.py` | Repository path setup for pytest. |
| `tests/test_rider_association.py` | Consistent rider-on-bike association & distant pedestrian rejection. |
| `tests/test_violation_engine.py` | Triple-riding count threshold (`>=3`), cooldown duplicate suppression, `PENDING_REVIEW`, and uncalibrated overspeed blocking. |
| `tests/test_speed_estimator.py` | `uncalibrated` handling, homography speed math, invalid/non-increasing timestamps, jump/ID-switch rejection, and MAE/RMSE metrics. |
| `tests/test_helmet_classifier.py` | Missing-weight `uncertain` fallback, tiny/blurry crop rejection, confidence abstention, smoothing, and detection-label normalization. |
| `tests/test_ocr_and_plate.py` | Indian plate regex normalization, multi-frame voting (`min_votes=2`), CER/exact-match batch scoring, and missing plate-weight warning. |
| `tests/test_database.py` | SQLite CRUD across tables, review updates, `backfill_violation_plate()`, and `get_related_bike_context()`. |
| `tests/test_video_processor.py` | Streaming synthetic video end-to-end test & zoomed ROI occluded 3-rider recovery test. |
| `tests/test_challan.py` | `DRY_RUN` non-sending, unapproved event rejection, invalid email rejection, `DEMO` PDF banner verification, duplicate-send guard, and password redaction in `send_error`. |

#### `docs/` — Supporting Academic Documentation
- `docs/DATASETS.md` — Public dataset URLs, access notes, licences, and leakage-free split instructions.
- `docs/MODEL_TRAINING.md` — Colab/Kaggle GPU workflow, VRAM batch-size tuning, and weight export steps.
- `docs/CAMERA_CALIBRATION.md` — Fixed-camera road-plane homography calibration & MAE/RMSE validation protocol.
- `docs/PROJECT_REPORT_OUTLINE.md` — Chapter-by-chapter MCA dissertation/report structure.

---

## 4. Quick Start & Commands

### Option A: Zero-Setup One-Click Launch (Recommended)
Bundled weights (`yolo11s.pt`, `yolo11n.pt`, `models/helmet_best.pt`, `models/plate_best.pt`) are already included in the repository:
- **Windows Web GUI**: Double-click `run_app.bat` (auto-creates `.venv`, installs dependencies, detects NVIDIA GPU for CUDA PyTorch, creates `.env`, and opens `http://localhost:8501`).
- **Windows Desktop GUI**: Double-click `run_gui.bat` (auto-creates `.venv` and launches `gui_app.py`).
- **Linux / macOS**:
  ```bash
  chmod +x run.sh
  ./run.sh
  ```

### Option B: Manual Virtual Environment Setup
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# Optional (NVIDIA GPU / GTX 1650 CUDA 12.4):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

pip install -r requirements.txt
# Or lightweight CPU-only without PaddleOCR:
# pip install -r requirements-cpu.txt

python diagnose.py
streamlit run app.py
# Or native desktop GUI:
python gui_app.py
```

---

## 5. Streamlit & Desktop GUI Overview

### Streamlit Web GUI (`app.py`, 7 Tabs)
1. **Overview**: KPIs, violation counts by type, **Module Readiness** status checklist, and recent events distinguishing `Real/Uploaded` vs `SYNTHETIC SAMPLE`.
2. **Video & Stream Analysis**: Upload MP4/AVI/MOV/MKV, run the synthetic demo clip, or connect CCTV/RTSP/Webcam streams with live annotated frame preview and `.mp4` export.
3. **Violations & Evidence**: Filterable queue (`NO_HELMET`, `TRIPLE_RIDING`, `OVERSPEED`), snapshot viewer, `APPROVED` / `REJECTED` / `UNCERTAIN` review workflow, plate override, CSV export, and deletion.
4. **e-Challan Review**: Combined co-occurring violation display (`NO_HELMET + TRIPLE_RIDING`), OCR hints, `DRY_RUN=true` banner, provisional PDF download, authorized recipient confirmation, resend guard, and SQLite audit history.
5. **Speed & Calibration**: `UNCALIBRATED` notice, frame capture directly from local sample videos (or image upload), 4-point road-plane homography polygon preview, `config.yaml` save, and ground-truth MAE/RMSE calculator.
6. **Model Performance**: Displays genuine metric JSON artifacts from `models/metrics/` and actual SQLite `model_runs` benchmark rows.
7. **Settings & Diagnostics**: Live `config.yaml` editor, expired evidence retention purge, and `diagnose.py` JSON output.

### Native Desktop GUI (`gui_app.py`, 4 Tabs)
1. **Live Video Analyzer**: Pick local videos or generate synthetic demo, render annotated frames live in Tkinter, and view candidate events.
2. **Streamlit Web GUI**: Start/stop `app.py` and stream server logs.
3. **Diagnostics & Folders**: Run hardware probe and open `evidence/`, `exports/`, `exports/challans/`, and `models/` directly.
4. **Config & e-Challan `.env`**: Configure `device`, `low_memory_mode`, and inspect `DRY_RUN` mode.

---

## 6. Real Held-Out Evaluation Results (`models/metrics/`)

All metrics below were measured on held-out public evaluation sets (no fabricated numbers):

| Module | Evaluation Dataset & Licence | Sample Size | Measured Metrics |
|---|---|---|---|
| **Helmet Detector** (`models/helmet_best.pt`) | `shravya11/bike-helmet-dataset` (`test`, CC-BY-4.0) | `64` images (`187` instances) | Precision: `0.7697`, Recall: `0.5949`, mAP50: `0.6788`, mAP50-95: `0.3652` |
| **Plate Detector** (`models/plate_best.pt`) | `Dataclusterlabspvtltd/indian-number-plates-dataset` (CC-BY-NC-ND-4.0) | `47` images (`52` instances) | Precision: `0.6489`, Recall: `0.5192`, mAP50: `0.3758`, mAP50-95: `0.2458` |
| **OCR Baseline** (`PaddleOCR PP-OCRv4 en`) | `zenitsu09/indian-number-plate` (deduplicated unique `plate_text` crops) | `100` crops | Exact Match: `0.32`, Character Error Rate (`CER`): `0.2837` |

> **Honest Limitations:**
> - `morsetechlab/yolov11-license-plate-detection` notes train/test overlap in its upstream Roboflow source dataset; its `0.3758` mAP50 on Datacluster Indian plates reflects real cross-dataset generalization and motivates fine-tuning via Notebook 04.
> - `PaddleOCR` (`0.32` single-crop exact match) relies on multi-frame voting (`PlateVoter`) to improve track-level reliability and leaves low-confidence/partial reads as `unverified`.
> - Speed estimation is **uncalibrated** by default and **cannot** produce valid physical `km/h` on moving/chase cameras.

---

## 7. Local Windows Deployment (GTX 1650 / Intel i5 / 8 GB RAM)

`config.yaml` ships tuned for 4 GB VRAM / 8 GB RAM laptops:
```yaml
runtime:
  device: auto              # Automatically selects cuda:0 when available, else CPU
  image_size: 512           # Keeps VRAM & RAM bounded
  frame_stride: 2           # Processes every 2nd frame
  max_video_workers: 1
  low_memory_mode: true     # Avoids full-frame copies & runs gc.collect() + cuda.empty_cache()
  batch_size: 1
```
Run `python diagnose.py` at any time to verify Python, PyTorch, CUDA, GPU VRAM, OpenCV, Ultralytics, PaddleOCR, Streamlit, ReportLab, Tkinter, and weight paths.

---

## 8. e-Challan Email Configuration (`.env`)

Copy `.env.example` to `.env` (excluded by `.gitignore`):
```env
DRY_RUN=true
SMTP_HOST=smtp.gmail.com
SMTP_PORT=587
SMTP_USE_TLS=true
SMTP_TIMEOUT_SECONDS=15
SMTP_USERNAME=your_demo_sender@gmail.com
SMTP_PASSWORD=use_a_google_app_password_not_your_regular_password
SMTP_FROM_NAME=Smart Traffic AI Demo
SMTP_FROM_EMAIL=your_demo_sender@gmail.com
DEMO_OPERATOR_CONTACT=traffic-ai-demo@example.edu
```
- **Gmail Users**: Enable 2-Step Verification and generate a Google **App Password**; never store your normal Google password.
- **No Password Persistence**: Passwords are never saved to SQLite and are redacted (`***REDACTED***`) in `send_error`.

---

## 9. Running Automated Tests

```bash
pytest -v
```
All **20 unit and integration tests** pass (`20 passed` across `tests/test_*.py`), using mocked SMTP and synthetic frames where external servers or camera hardware are absent.

---

## 10. Implementation Status Summary

| Feature / Component | Status | Notes |
|---|---|---|
| Core CV pipeline, SQLite 8-table DB, Evidence & Retention | **Implemented & Tested** | `src/` modules + pytest verified |
| 7-Page Streamlit Web GUI & 4-Tab Desktop GUI | **Implemented & Live-Verified** | `app.py` & `gui_app.py` |
| Provisional e-Challan PDF & Human-Gated SMTP (`DRY_RUN=true`) | **Implemented & Tested** | `challan/` + mocked SMTP tests |
| Helmet & Plate Detection + PaddleOCR Baseline | **Bundled & Evaluated** | Real metrics in `models/metrics/*.json`; domain fine-tuning available via Notebooks 03–04 |
| Custom Traffic Vehicle Model (`models/vehicle_best.pt`) | **Optional Training** | Runs with bundled `yolo11s.pt` baseline until Notebook 02 is trained on your dataset |
| Fixed-Camera Speed Estimation | **Calibration-Pending** | Requires stationary roadside camera + 4 measured points in Tab 5 + ground-truth MAE/RMSE validation |
