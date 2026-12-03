# Dataset Sources, Licences, and Preparation Guide

Keep task-specific datasets separated unless class IDs are explicitly harmonized and logged in `dataset_manifest.json`.

## Candidate Public Sources (Verify Access & Licence Before Use)

| Task | Source | URL | Access / Licence Notes |
|---|---|---|---|
| Vehicles & riders | Roboflow Universe | https://universe.roboflow.com/ | Supply your own Roboflow API key, workspace, project, and version; check per-dataset CC/MIT/custom licence |
| Traffic scenes | BDD100K | https://www.bdd100k.com/ | Requires account registration & research agreement |
| Traffic analytics | AI City Challenge | https://www.aicitychallenge.org/2024-data-and-evaluation/ | Requires competition registration & terms acceptance |
| Indian number plates | Indian Number Plates Dataset | https://github.com/datacluster-labs/Indian-Number-Plates-Dataset | Check repository licence; sample/full subsets may require attribution or commercial permission |
| Speed calibration | BrnoCompSpeed | https://github.com/JakubSochor/BrnoCompSpeed | Fixed-camera road traffic with measured ground-truth speed & camera calibration |
| Trajectory/speed | highD Dataset | https://levelxdata.com/highd-dataset/ | Academic request/approval required |
| ALPR / OCR | UFPR-ALPR | https://web.inf.ufpr.br/vri/databases/ufpr-alpr/ | Academic request required; Brazilian plates (useful for pipeline benchmarking, not Indian plate distribution) |

## Required Directory Layouts

### YOLO Detection (`vehicle_rider` and `indian_plates`)
```text
dataset/
  data.yaml
  images/train/
  images/val/
  images/test/
  labels/train/
  labels/val/
  labels/test/
```

### Helmet Classification (`helmet_cls`)
```text
helmet_cls/
  train/helmet/
  train/no_helmet/
  val/helmet/
  val/no_helmet/
  test/helmet/
  test/no_helmet/
```

## Leakage Prevention
Always split by **source video, camera, or recording session**—never randomly shuffle consecutive video frames across `train`, `val`, and `test`.
