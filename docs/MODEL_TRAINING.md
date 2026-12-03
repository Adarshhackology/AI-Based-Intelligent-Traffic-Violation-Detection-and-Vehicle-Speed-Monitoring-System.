# Model Training & Evaluation Guide

## Hardware Recommendation
- **Training**: Google Colab T4/L4 GPU or Kaggle P100/T4 GPU (free/pro tiers) is strongly recommended.
- **Local Inference (HP Pavilion Gaming: GTX 1650 4 GB VRAM, i5, 8 GB RAM)**: Run inference locally with `imgsz=512`, `batch_size=1`, and `frame_stride=2`. If experimenting with local fine-tuning, reduce `batch=4` or `batch=2` and `imgsz=416` to prevent CUDA out-of-memory errors.

## Notebook Execution Order
1. `notebooks/01_dataset_download_prepare.ipynb`: Prepares raw datasets, builds `dataset_manifest.json`, validates bounding boxes (`0 <= x,y,w,h <= 1`), and harmonizes class names.
2. `notebooks/02_train_vehicle_rider_yolo11.ipynb`: Trains `yolo11n.pt` on harmonized vehicle/person classes and evaluates mAP50, mAP50-95, precision, and recall vs pretrained baseline on the held-out test split.
3. `notebooks/03_train_helmet_classifier.ipynb`: Trains `yolo11n-cls.pt` (or MobileNetV3) on head crops and logs confusion matrix + F1 score.
4. `notebooks/04_train_plate_detector_and_ocr.ipynb`: Trains `yolo11n.pt` for `number_plate` boxes and evaluates PaddleOCR exact-match accuracy and Character Error Rate (CER).
5. `notebooks/05_tracking_speed_integration.ipynb`: Tests ByteTrack persistence, rider association, and speed MAE/RMSE.

## Exporting Weights & Metrics to Local App
Copy trained weights into `models/`:
- `models/vehicle_best.pt`
- `models/helmet_best.pt`
- `models/plate_best.pt`

Copy real evaluation JSON files into `models/metrics/` so the Streamlit **Model Performance** page displays measured results without fabricating anything.
