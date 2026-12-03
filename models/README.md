# Model Weights & Releases

Large `.pt` / `.onnx` weights are excluded from Git via `.gitignore`.
Use **Git LFS** or **GitHub Releases** to distribute trained weights.

## Expected Local Model Paths (configured in `config.yaml`)

| Task | Default Path | Source | Notes |
|---|---|---|---|
| Vehicle & person detection | `models/vehicle_best.pt` | `02_train_vehicle_rider_yolo11.ipynb` | Falls back to `yolo11n.pt` (COCO baseline) with warning |
| Helmet detection | `models/helmet_best.pt` | `sharathhhhh/safetyHelmet-detection-yolov8` (Apache-2.0) or `03_train_helmet_classifier.ipynb` | Classes `With helmet` / `Without helmet` normalized uniformly; abstains (`uncertain`) when missing or low confidence |
| Number plate detector | `models/plate_best.pt` | `morsetechlab/yolov11-license-plate-detection` (`license-plate-finetune-v1n.pt`, AGPL-3.0) or `04_train_plate_detector_and_ocr.ipynb` | Upstream dataset notes train/test overlap; validate on your own held-out Indian plates before reporting metrics |

## Optional Metrics Directory

Place actual validation/training outputs in `models/metrics/` (for example `vehicle_metrics.json`, `helmet_metrics.json`, `plate_metrics.json`, `ocr_metrics.json`, `speed_validation.json`).
The Streamlit **Model Performance** tab reads only real files found in `models/metrics/` and never displays fabricated metrics.

## Git LFS Setup (optional)

```bash
git lfs install
git lfs track "models/*.pt"
git add .gitattributes
```
