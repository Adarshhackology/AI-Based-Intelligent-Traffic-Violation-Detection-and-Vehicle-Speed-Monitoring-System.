# Fixed-Camera Road-Plane Homography Calibration

YOLO object detection produces 2D pixel bounding boxes—it **cannot** directly predict physical speed (km/h). Speed estimation requires a **stationary camera** and a projective homography $H$ mapping road-plane image pixels $(u, v)$ to real-world metre coordinates $(X, Y)$.

## Step-by-Step Calibration
1. Mount the camera rigidly (no pan, tilt, zoom changes, or heavy vibration).
2. Capture one reference frame of the empty or lightly trafficked road.
3. Identify 4 clearly visible landmarks lying on the **same flat road surface** (e.g., lane-line corners, crosswalk corners, painted road markers) forming a convex quadrilateral.
4. Measure the real-world distances in metres between those 4 points (e.g., lane width = `3.5 m`, longitudinal segment = `10.0 m`).
5. Open the **5. Speed & Calibration** page in the Streamlit GUI, upload the reference frame, enter the 4 pixel coordinates `(P1..P4)` and corresponding world coordinates `(W1..W4)` in the exact same order, verify the overlay polygon matches the road surface, and save to `config.yaml`.

## Validation Requirements
- Never use placeholder coordinates as real calibration.
- Validate estimated speeds against a radar gun, GPS-logged test vehicle, or BrnoCompSpeed ground truth.
- Report **MAE (Mean Absolute Error)** and **RMSE (Root Mean Squared Error)** in km/h before quoting speed accuracy.
