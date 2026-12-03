# Smart Traffic AI: AI-Powered Intelligent Traffic Violation Detection & Vehicle Speed Monitoring

An MCA-level computer vision and decision-support prototype built with **Python 3.10–3.12, PyTorch, Ultralytics YOLO11, ByteTrack, OpenCV, PaddleOCR, SQLite, ReportLab, Tkinter Desktop GUI, and Streamlit**.

> **Full Documentation:** Read **[PROJECT_COMPLETE_GUIDE.md](PROJECT_COMPLETE_GUIDE.md)** for the complete architecture, module reference, included weights & real measured metrics, database schema, calibration guide, e-Challan setup, and test details.

> **One-Click Clone & Run:** Bundled weights (`yolo11s.pt`, `yolo11n.pt`, `models/helmet_best.pt`, `models/plate_best.pt`) are included. Double-click `run_app.bat` (Web GUI) or `run_gui.bat` (Desktop GUI) on Windows—or run `./run.sh` on Linux/macOS—and first-time setup runs automatically!

> **Academic Safety & Legal Notice:** This system is a research/academic decision-support prototype. Candidate detections (`NO_HELMET`, `TRIPLE_RIDING`, `OVERSPEED`) and provisional e-Challan PDFs/emails are **not** official government notices and must never be used for automated enforcement or fine issuance. Human operator review is mandatory.

---

## Key Features & GUI Interfaces

1. **Native Desktop GUI (`gui_app.py` via `run_gui.bat`)**:
   - Live annotated video/webcam/RTSP preview canvas with Start/Stop controls
   - One-click Synthetic Test Video generator & runner
   - One-click Streamlit Web Dashboard launcher + live server logs
   - Hardware/CUDA/Model diagnostic inspector and quick folder shortcuts
   - Runtime & `.env` (`DRY_RUN`) safety settings editor
2. **Full 7-Page Streamlit Web GUI (`app.py` via `run_app.bat`)**:
   - **Overview**: Source/track/violation KPIs, charts, real vs synthetic origin tagging
   - **Video & Stream Analysis**: Upload MP4/AVI/MOV/MKV, CCTV/RTSP/Webcam, or Synthetic sample test video; frame-by-frame streaming (low-memory safe) with live annotated preview & MP4 export
   - **Violations & Evidence Review**: Filterable queue, snapshot viewer, Approve / Reject / Uncertain human review workflow, CSV export, retention purge
   - **e-Challan Review (`challan/`)**: `DEMO / PROVISIONAL — NOT AN OFFICIAL GOVERNMENT CHALLAN` PDF generation, preview/download, recipient email confirmation, `DRY_RUN=true` default, explicit Send confirmation, duplicate resend guard, SQLite audit log
   - **Speed & Interactive Calibration**: Visual 4-point road-plane homography setup, frame overlay preview, MAE/RMSE ground-truth validator (`uncalibrated` until calibrated)
   - **Model Performance**: Loads only real metrics JSONs from `models/metrics/` and local `model_runs` benchmarks (never fabricates scores)
   - **Settings & Diagnostics**: Full `config.yaml` editor and `diagnose.py` system probe

---

## Local Windows Setup (HP Pavilion Gaming: GTX 1650, Intel i5, 8 GB RAM)

### Option A: Automated Windows Setup
Double-click `setup_windows.bat` (or run from Command Prompt), then launch:
- Desktop GUI: `run_gui.bat`
- Streamlit Web GUI: `run_app.bat`

### Option B: Manual Virtual Environment Setup
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# Optional: Install CUDA-enabled PyTorch for GTX 1650 (requires compatible NVIDIA driver):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

pip install -r requirements.txt
# Or for lightweight CPU-only without PaddleOCR:
# pip install -r requirements-cpu.txt
```

Run diagnostics at any time:
```bash
python diagnose.py
```

Launch GUIs:
```bash
streamlit run app.py
# OR native desktop GUI:
python gui_app.py
```

### Low-Memory / GTX 1650 Notes
- `config.yaml` defaults to `runtime.low_memory_mode: true`, `image_size: 512`, `frame_stride: 2`, `batch_size: 1`.
- Videos are streamed frame-by-frame (`cv2.VideoCapture`) and never cached wholly in RAM.
- If CUDA is unavailable, `src/utils.py` automatically falls back to CPU with a clear warning.
- Missing `helmet_best.pt` or `plate_best.pt` weights disable only those modules with explicit warnings; the app remains runnable with only the vehicle detector.

---

## Colab / Kaggle Training Pipeline

Run the notebooks in `notebooks/` in strict numerical order:
1. `00_pipeline_index.ipynb` — Pipeline overview & environment check
2. `01_dataset_download_prepare.ipynb` — Roboflow / Kaggle / manual ZIP import, `dataset_manifest.json`, YOLO label validation & class harmonization
3. `02_train_vehicle_rider_yolo11.ipynb` — Train YOLO11n vehicle/person detector → `models/vehicle_best.pt` + `models/metrics/vehicle_metrics.json`
4. `03_train_helmet_classifier.ipynb` — Train YOLO11n-cls / MobileNetV3 helmet classifier → `models/helmet_best.pt` + `models/metrics/helmet_metrics.json`
5. `04_train_plate_detector_and_ocr.ipynb` — Train YOLO11n plate detector → `models/plate_best.pt` + PaddleOCR CER / exact-match evaluation
6. `05_tracking_speed_integration.ipynb` — ByteTrack tracking, homography speed MAE/RMSE validation & local export

After training on Colab/Kaggle, copy `vehicle_best.pt`, `helmet_best.pt`, and `plate_best.pt` into `models/` and optional evaluation JSONs into `models/metrics/`.

---

## Provisional e-Challan Email Configuration (`.env`)

Copy `.env.example` to `.env` (excluded from Git by `.gitignore`). Keep `DRY_RUN=true` until testing with an authorized recipient:
- For Gmail SMTP (`smtp.gmail.com:587`), enable 2-Step Verification and create an **App Password**; never put your regular Google password in `.env`.
- Passwords are never saved to SQLite or logged in `send_error`.

---

## Running Tests

```bash
pytest -v
```
