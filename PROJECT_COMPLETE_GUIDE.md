# Smart Traffic AI — Complete Project Guide

**Project Title:** AI-Powered Intelligent Traffic Violation Detection and Vehicle Speed Monitoring System  
**Repository:** https://github.com/Adarshhackology/AI-Based-Intelligent-Traffic-Violation-Detection-and-Vehicle-Speed-Monitoring-System.  
**Type:** Academic Decision-Support Prototype (MCA-Level Computer Vision & ML System)

> **Important Legal & Safety Notice:** This prototype generates **candidate** detections (`NO_HELMET`, `TRIPLE_RIDING`, `OVERSPEED`) and **provisional** demonstration e-Challan PDFs/emails (`DEMO / PROVISIONAL — NOT AN OFFICIAL GOVERNMENT CHALLAN`). It carries **no legal validity**, never automatically issues fines, never looks up vehicle owners, and requires human operator approval before any action. Email dispatch defaults to `DRY_RUN=true`.

---

## 1. Zero-Setup Quick Start (Clone & Run)

Because this repository bundles the lightweight pretrained/open model weights (`yolo11s.pt`, `yolo11n.pt`, `models/helmet_best.pt`, `models/plate_best.pt`) and auto-bootstrapping launch scripts, anyone can clone or download it and run immediately:

### Windows 10/11 (One-Click)
1. Clone or download ZIP from GitHub and extract.
2. Double-click **`run_app.bat`** (Streamlit Web GUI at `http://localhost:8501`) or **`run_gui.bat`** (Native Tkinter Desktop GUI).
   - On first launch, if `.venv` does not exist yet, the launcher automatically runs `setup_windows.bat`, creates `.venv`, detects NVIDIA GPU (`nvidia-smi`) for CUDA PyTorch, installs dependencies, copies `.env.example` → `.env` (`DRY_RUN=true`), runs `diagnose.py`, and starts the GUI!

### Linux / macOS
```bash
chmod +x run.sh
./run.sh
```

### Verify Environment & Tests Manually
```bash
python diagnose.py
pytest -v
```

---

## 2. System Architecture & Processing Pipeline

```mermaid
flowchart LR
    A["Video / CCTV / RTSP / Webcam"] --> B["VideoProcessor (Streaming, Low-Memory)"]
    B --> C["VehicleDetector (YOLO11 + ByteTrack)"]
    C --> D["TrackManager (Smoothing + Stale Pruning)"]
    C --> E["RiderAssociator (Geometry + Temporal + Zoomed ROI)"]
    E --> F["HelmetClassifier (Head Crop + Blur/Size Gate + Smoothing)"]
    C --> G["PlateDetector (Scoped Vehicle ROI) + PaddleOCR + PlateVoter"]
    D --> H["SpeedEstimator (4-Point Road Homography)"]
    E --> I["ViolationEngine (Multi-Frame Streak + Dedup)"]
    F --> I
    G --> I
    H --> I
    I --> J["EvidenceManager (Snapshots + Clips + Retention)"]
    I --> K["TrafficDatabase (SQLite: 8 Tables)"]
    K --> L["Streamlit 7-Page GUI & Tkinter Desktop GUI"]
    K --> M["ChallanService (DEMO PDF + Human-Gated SMTP)"]
```

### Core Capabilities Implemented
1. **Multi-Class Vehicle & Person Detection (`src/detector.py`)**: Detects `person`, `motorcycle`, `bicycle`, `car`, `bus`, `truck` with configurable `class_aliases` in `config.yaml` (never assumes fixed class IDs). Includes `detect_people_in_motorcycle_roi()`—a zoomed secondary pass with `iou=0.75` to recover heavily occluded triple-riders on head-on motorcycles.
2. **Persistent Multi-Object Tracking (`src/tracker.py`)**: Ultralytics ByteTrack tracking with exponential foot-point smoothing, bounded track history, and automatic stale track expiration.
3. **Rider-to-Motorcycle Association (`src/rider_association.py`)**: Matches riders to motorcycles via horizontal alignment, lower-torso/hip overlap, IoU, ambiguity discounting when two bikes overlap, and multi-frame temporal consistency (returns `"unknown"` until confirmed).
4. **Helmet Verification (`src/helmet_classifier.py`)**: Supports both YOLO classification (`probs`) and YOLO detection (`boxes`, e.g., `With helmet` / `Without helmet`), checks minimum head crop dimensions (`24 px`) and Laplacian-variance blur (`>= 40.0`), applies multi-frame smoothing, and abstains (`"uncertain"`) when evidence or weights are insufficient.
5. **Triple-Riding Detection (`src/violation_engine.py`)**: Flags `TRIPLE_RIDING` when `>= 3` riders are consistently associated over `triple_riding_frames` (default `3`), suppressing duplicates for `dedup_cooldown_seconds` (`15s`).
6. **ANPR Plate Detection & OCR (`src/plate_detector.py`, `src/ocr.py`)**: Localizes plates inside each tracked vehicle's expanded lower/rear/front ROI (`imgsz=480`), upscales (`>= 160 px`) with CLAHE + unsharp sharpening, runs `PaddleOCRBackend` (`0°` fast path with `±5°` fallback), normalizes Indian plate strings (`^[A-Z]{2}\d{1,2}[A-Z]{0,3}\d{1,4}$`), votes across frames (`PlateVoter`), and backfills earlier `PENDING_REVIEW` violations on the same track (`backfill_violation_plate()`).
7. **Fixed-Camera Speed Estimation (`src/speed_estimator.py`)**: Computes `speed_kmh = distance_metres / elapsed_seconds * 3.6` from 4-point road-plane homography (`cv2.findHomography`). Rejects invalid timestamps and implausible tracking jumps (`max_jump_metres`, `max_plausible_kmh`). Strictly reports `"uncalibrated"` until calibrated with real-world road measurements.
8. **Evidence & SQLite Persistence (`src/evidence.py`, `src/database.py`)**: Saves annotated JPEG snapshots, optional short `.mp4` clips, CSV exports, and retention purge across 8 SQLite tables (`sources`, `tracks`, `detections`, `violations`, `ocr_reads`, `speed_measurements`, `model_runs`, `challans`).
9. **Provisional Demo e-Challan Module (`challan/`)**: Generates clearly watermarked `DEMO / PROVISIONAL — NOT AN OFFICIAL GOVERNMENT CHALLAN` PDFs (`reportlab` with pure-Pillow PDF fallback), enforces `APPROVED` human review, validates recipient email, defaults to `DRY_RUN=true`, guards against accidental duplicate sends, never includes payment/UPI links, and redacts SMTP passwords from `send_error`.

---

## 3. Graphical User Interfaces

### A. 7-Page Streamlit Web GUI (`app.py`, port `8501`)
1. **1. Overview**: KPIs (`Processed Sources`, `Tracked Objects`, `Candidate Violations`, `Pending Review`), bar chart by violation type, **Module Readiness** checklist, and recent events tagged `Real/Uploaded` vs `SYNTHETIC SAMPLE`.
2. **2. Video & Stream Analysis**: Upload MP4/AVI/MOV/MKV, run the clearly labelled synthetic demo clip, or connect to CCTV/RTSP/Webcam. Streams frame-by-frame (`low_memory_mode`), displays live progress, FPS, RAM, annotated frame preview, and `.mp4` download.
3. **3. Violations & Evidence**: Filter by type/status/origin, view evidence snapshots, inspect full JSON metadata, **Approve / Reject / Mark Uncertain / Delete**, override plate text after visual check, and export CSV.
4. **4. e-Challan Review**: Shows all co-occurring violations on the same bike (e.g., `NO_HELMET + TRIPLE_RIDING`), displays unverified OCR hints, lets operators approve/reject, generate/download the provisional DEMO PDF, confirm recipient email, and dispatch (or `DRY_RUN`) with audit history.
5. **5. Speed & Calibration**: Shows calibration status, lets operators upload an image **or capture any frame directly from a local sample video**, overlay the 4-point homography quadrilateral, save `config.yaml`, and compute MAE/RMSE against ground-truth speeds.
6. **6. Model Performance**: Reads **only** genuine metric JSON artifacts from `models/metrics/` and logged SQLite `model_runs` benchmarks.
7. **7. Settings & Diagnostics**: Live `config.yaml` editor, expired evidence purge, and hardware/CUDA/package diagnostics (`diagnose.py`).

### B. Native Windows Desktop GUI (`gui_app.py`, Tkinter)
- **Live Video Analyzer**: Browse videos or generate synthetic demo, watch real-time annotated frames on a native canvas, monitor FPS/events.
- **Streamlit Web GUI Launcher**: Start/stop `app.py` and open browser in one click.
- **Diagnostics & Folders**: Run system probe and open `evidence/`, `exports/`, `exports/challans/`, and `models/`.
- **Config & `.env` Safety Settings**: Toggle `device`, `low_memory_mode`, and verify `DRY_RUN`.

---

## 4. Included Model Weights & Measured Evaluation Metrics

| Weight File | Source & Licence | Task | Notes |
|---|---|---|---|
| `yolo11s.pt` / `yolo11n.pt` | Ultralytics YOLO11 (AGPL-3.0) | Vehicle & person baseline | COCO pretrained (`person`, `motorcycle`, `car`, `bus`, `truck`, `bicycle`); train Notebook 02 for custom traffic domains |
| `models/helmet_best.pt` | `sharathhhhh/safetyHelmet-detection-yolov8` (Apache-2.0) | Helmet vs No-Helmet | Classes `{0: 'With helmet', 1: '  Without helmet'}` normalized uniformly |
| `models/plate_best.pt` | `morsetechlab/yolov11-license-plate-detection` (`v1s`, AGPL-3.0) | License Plate localization | Upstream README notes train/test overlap in source dataset; validate on your own Indian plate split |

### Real Held-Out Evaluations Saved in `models/metrics/`
- **Helmet Detection (`models/metrics/helmet_metrics.json`)** on `shravya11/bike-helmet-dataset` (`test` split, `CC-BY-4.0`, `64` images / `187` instances):
  - `precision`: `0.7697` | `recall`: `0.5949` | `mAP50`: `0.6788` | `mAP50_95`: `0.3652`
- **Plate Detection (`models/metrics/plate_metrics.json`)** on `Dataclusterlabspvtltd/indian-number-plates-dataset` (`CC-BY-NC-ND-4.0`, `47` images / `52` instances):
  - `precision`: `0.6489` | `recall`: `0.5192` | `mAP50`: `0.3758` | `mAP50_95`: `0.2458`
- **ANPR OCR Baseline (`models/metrics/ocr_metrics.json`)** — `PaddleOCR (PP-OCRv4 en)` on `100` unique `plate_text` crops from `zenitsu09/indian-number-plate`:
  - `exact_match`: `0.32` | `cer`: `0.2837`

### Known Physical & Hardware Limitations
- **Moving vs Fixed Cameras**: Static road-plane homography cannot measure physical `km/h` on moving/handheld/chase cameras. Use a stationary roadside camera and 4 measured road landmarks for valid speed readings.
- **Head-on Occlusion**: Zoomed secondary ROI person detection significantly improves occluded triple-riding recovery, though extreme single-file occlusion can still cause count variation across frames.
- **GTX 1650 (4 GB VRAM) / 8 GB RAM**: Tuned for `low_memory_mode: true`, `image_size: 512`, `frame_stride: 2`, `batch_size: 1`, periodic `gc.collect()` + `torch.cuda.empty_cache()`. Real-time multi-camera streaming is not claimed on 8 GB RAM laptops.

---

## 5. Complete Repository File Map

```text
smart-traffic-ai/
├── app.py                          # 7-page Streamlit Web GUI
├── gui_app.py                      # Native Windows Tkinter Desktop GUI
├── diagnose.py                     # CLI hardware/CUDA/package/weights diagnostic tool
├── config.yaml                     # Runtime, thresholds, calibration, DB & evidence config
├── .env.example                    # Safe SMTP / DRY_RUN=true template
├── .gitignore                      # Excludes .env, .venv, *.db, raw datasets, evidence, runs
├── requirements.txt                # Full dependencies (PyTorch, Ultralytics, PaddleOCR, Streamlit, ReportLab)
├── requirements-cpu.txt            # Lightweight CPU-only dependencies
├── setup_windows.bat               # Windows .venv + CUDA/CPU setup script
├── run_app.bat                     # Auto-setup + launch Streamlit GUI
├── run_gui.bat                     # Auto-setup + launch Desktop GUI
├── run.sh                          # Auto-setup + launch Streamlit GUI (Linux/macOS)
├── PROJECT_COMPLETE_GUIDE.md       # This complete project documentation
├── README.md                       # Quick-start guide
├── yolo11n.pt / yolo11s.pt         # Baseline vehicle/person weights
├── models/
│   ├── README.md                   # Weights & metrics guide
│   ├── helmet_best.pt              # Helmet detector weights
│   ├── plate_best.pt               # Number plate detector weights
│   └── metrics/*.json              # Real held-out evaluation metrics
├── src/                            # Modular CV, tracking, OCR, speed, DB & orchestrator
├── challan/                        # Provisional DEMO PDF generator & SMTP service
├── notebooks/                      # Ordered Colab/Kaggle training & prep notebooks (00–05)
├── tests/                          # 20 pytest unit/integration tests
├── docs/                           # Dataset, training, calibration & report outline docs
└── data/, evidence/, exports/      # Local runtime directories
```

---

## 6. Training Notebooks Order (`notebooks/`)
Run on Google Colab (T4/L4 GPU) or Kaggle GPU in strict order:
1. `00_pipeline_index.ipynb` — Pipeline index & GPU environment check
2. `01_dataset_download_prepare.ipynb` — Roboflow/Kaggle/ZIP import, `dataset_manifest.json`, YOLO label validation
3. `02_train_vehicle_rider_yolo11.ipynb` — Train `vehicle_best.pt` and compare vs baseline
4. `03_train_helmet_classifier.ipynb` — Train `helmet_best.pt`
5. `04_train_plate_detector_and_ocr.ipynb` — Train `plate_best.pt` and evaluate OCR Exact-Match & CER
6. `05_tracking_speed_integration.ipynb` — End-to-end tracking & speed MAE/RMSE validation

---

## 7. Email e-Challan Configuration (`.env`)
Copy `.env.example` to `.env` (never commit `.env`):
```env
DRY_RUN=true
SMTP_HOST=smtp.gmail.com
SMTP_PORT=587
SMTP_USE_TLS=true
SMTP_USERNAME=your_demo_sender@gmail.com
SMTP_PASSWORD=use_a_google_app_password_not_your_regular_password
SMTP_FROM_NAME=Smart Traffic AI Demo
SMTP_FROM_EMAIL=your_demo_sender@gmail.com
```
For Gmail, enable 2-Step Verification and generate an **App Password**; never use your regular account password. Keep `DRY_RUN=true` for classroom/academic demonstrations.

---

## 8. Test Suite (`pytest -v`)
20 automated tests cover:
- Rider association geometry & multi-frame confirmation (`tests/test_rider_association.py`)
- Violation thresholds, uncalibrated overspeed blocking & duplicate suppression (`tests/test_violation_engine.py`)
- Speed homography math, invalid timestamps, implausible jumps & MAE/RMSE (`tests/test_speed_estimator.py`)
- Helmet missing weights, tiny/blurry crop gating, confidence abstention & label normalization (`tests/test_helmet_classifier.py`)
- Indian plate normalization, multi-frame voting, CER & missing plate weights (`tests/test_ocr_and_plate.py`)
- SQLite CRUD, plate backfill & co-occurring bike context (`tests/test_database.py`)
- Streaming `VideoProcessor` & occluded 3-rider ROI recovery (`tests/test_video_processor.py`)
- Provisional DEMO e-Challan PDF banner, `DRY_RUN`, approval gate, resend guard & secret redaction (`tests/test_challan.py`)
