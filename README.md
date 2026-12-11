# CropGuardian AI

AI-powered crop intelligence and automation for high-value tomato agriculture: a vision pipeline that detects and classifies leaf disease, an economics-aware engine that decides whether (and how much) to spray, and a FastAPI + React stack that ties it to real rover/sensor hardware.

## System overview

```
Photo / camera frame
      │
      ▼
YOLOv8 leaf detection  (src/cropguardian/inference/detector.py)
      │  crop each detected leaf
      ▼
EfficientNetV2-S classification  (src/cropguardian/inference/predictor.py)
      │  disease class + confidence
      ▼
Grad-CAM heatmap  (src/cropguardian/inference/gradcam.py)  +  severity score Sv  (pipeline/severity.py)
      │
      ▼
CADRI / EIL decision engine  (pipeline/cadri_engine.py)
      │  combines Sv, classifier confidence, and live DHT22/soil/MQ135
      │  sensor readings against each pathogen's optimal conditions
      ▼
no_spray / light / moderate / full_spray / manual_inspection
      │
      ▼
Arduino bridge  (api/arduino_bridge.py)  →  car_4wd_serial.ino on the rover
```

A parallel, independent flat-threshold engine (`pipeline/warehouse_engine.py`) watches stored-produce warehouse sensors and drives ventilation — separate from the field spray decision above.

- **Detection → classification**: YOLOv8n locates leaves in a full-plant photo; each crop is classified into one of 15 classes (14 conditions + healthy) by a fine-tuned EfficientNetV2-S (98% on lab photos, lower in the field; see [Model performance](#model-performance)).
- **Explainability & severity**: Grad-CAM shows where the model looked. The severity score `Sv` is the discoloured share of the leaf, an estimate not yet checked against hand-outlined leaves.
- **Decision engine**: `pipeline/cadri_engine.py` computes an environmental-risk-aware CADRI score and compares it against an Economic Injury Level (EIL) derived from treatment cost vs. prevented yield loss, per disease. Ambiguous predictions (low confidence, narrow top-2 gap) are flagged for manual inspection instead of an automated spray decision.
- **Actuation**: decisions are translated into spray/fan commands and sent to the rover's microcontroller over a serial bridge, with per-tier cooldowns to avoid re-triggering a spray on every sensor report.
- **Dashboard**: a React SPA (`cropguardian/`) serves as the operator UI — live sensor readings, manual photo upload, camera-feed analysis, rover driving controls, spray history, and a disease library.

Changes backed by published sources are listed in [IMPROVEMENTS.md](IMPROVEMENTS.md). Speaker notes for a four-person presentation are in [presentation/PRESENTATION.md](presentation/PRESENTATION.md).

## Repository structure

| Path | Contents |
|---|---|
| `src/cropguardian/` | Core library: data loading/splitting, preprocessing, training pipeline, inference (detector, predictor, Grad-CAM, end-to-end pipeline), evaluation |
| `pipeline/` | Decision engines: `cadri_engine.py` (field spray decisions), `warehouse_engine.py` (ventilation) |
| `api/` | FastAPI backend: `main.py` (app + static frontend mount), `arduino_bridge.py` (serial bridge + `/analyze`), `car_router.py`, `camera_router.py`, `warehouse_router.py` |
| `cropguardian/` | React + Vite operator dashboard (see [cropguardian/README.md](cropguardian/README.md)) |
| `car_4wd_serial/` | Arduino sketch (`car_4wd_serial.ino`) for the rover's combined car/sensor/actuator microcontroller |
| `configs/` | Dataset, training, YOLO, and pathogen-parameter (`pathogen_params.json`) configuration |
| `datasets/` | Raw, processed, split, and manifest data assets (gitignored except manifests) |
| `training/` | One-off experiment scripts (PlantVillage split prep, EfficientNetV2-S train/finetune, YOLOv8 leaf detector train) |
| `models/` | Trained model checkpoints and exports (gitignored) |
| `artifacts/` | Generated reports, metrics, confusion matrices (gitignored) |
| `tools/` | Dataset-building utilities |
| `docs/` | Architecture notes |
| `tests/` | Unit and integration tests |
| `notebooks/` | Exploratory analysis |

## Model performance

The deployed classifier is **v3_ext**: EfficientNetV2-S, 384×384 input, 15 classes (14 conditions + healthy), trained on PlantVillage (lab), Tomato-Village (India, photographed leaves) and Bangladesh tomato-leaf photos. Measured through the app's own path (YOLO crop, then classifier):

| Test photos | Accuracy | Previous 10-class model |
|---|---|---|
| PlantVillage, lab (sample of 300) | 98.0% | 96.0% |
| Tomato-Village, all 461 | 78.1% | 19.5% |
| Tomato-Village, the 65 taken more than 15 s from any same-class training photo | 72.3% | not measured |

**Read the field numbers as optimistic.** The splits were made per photo, not per leaf. In Tomato-Village, 282 of 461 test photos share a capture second with a same-class training photo, and the 65 cleaner ones contain no Early or Late Blight at all, so blight accuracy on unseen field leaves is unmeasured. In the Bangladesh set, nearly every test photo has a near-identical training photo, so its 100% score says nothing about new leaves. Healthy field leaves are recognised only about half the time.

The old model's files (`artifacts/cropguardian_v2s_*`) are kept, but they have 10 classes and won't load with the current `CLASS_NAMES`.

Leaf detection uses a YOLOv8n model fine-tuned on a tomato leaf detection dataset (`artifacts/yolo_leaf_detector/`).

## Running the full stack

**Backend (FastAPI):**

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
uvicorn api.main:app --reload --port 8000
```

The backend also serves the built frontend from `cropguardian/dist/` at `/` (build it first — see below) so the dashboard and API share one origin. There is no authentication on the API itself; it trusts any client on the local network (localhost + RFC1918 private ranges).

**Frontend (dev mode, hot reload):**

```bash
cd cropguardian
npm install
npm run dev
```

Open the printed local URL (usually `http://localhost:5173`). See [cropguardian/README.md](cropguardian/README.md) for frontend-specific details. The dashboard sits behind a client-side password gate (`cropguardian2025`, hardcoded in `src/App.jsx`) — a demo access gate, not real authentication.

**Frontend (production build, served by the backend):**

```bash
cd cropguardian && npm run build
cd .. && uvicorn api.main:app --port 8000
```

## Training

Training is config-driven and selected via `dataset.name` in `configs/training.yaml`:

1. `plantvillage` — transfer learning from ImageNet on the lab-photographed PlantVillage dataset. Produces `models/plantvillage_best.keras` / `models/plantvillage_final.keras`.
2. `tomato_village` — continues training from the PlantVillage checkpoint (never restarts from ImageNet) on the real-world Tomato-Village Variant-a dataset. Produces `models/tomato_village_best.keras` / `models/tomato_village_final.keras`.

Additional stages can be added under `stages` in `configs/training.yaml` and `datasets` in `configs/datasets.yaml` with no source code changes; a stage can continue from an earlier stage's checkpoint via `source_model`.

```bash
python3 train.py
```

The deployed model was trained by the standalone scripts in `training/v3/` rather than this config-driven pipeline, on `datasets/cropguardian_v3/`, which was split per photo.

The next model trains on `datasets/cropguardian_v3_leaf/`, where no field leaf appears in two splits (`configs/leaf_split.csv`). It starts again from the 10-class model, which never saw a field photo. One command runs everything and can be stopped and restarted:

```bash
.venv/bin/python tools/build_cropguardian_v3.py --leaf-split   # only if the dataset folder is missing
caffeinate -i bash training/v3/train_leaf_split.sh
```

Grouping by leaf showed how few leaves the Bangladesh set holds: about 30, photographed roughly 85 times each. Cercospora Leaf Mold (2 leaves) and Insect Damage (3) have no other source, so their scores say little about new leaves until more photos are collected. The PlantVillage split is unchanged and isn't checked by leaf.

The deployed v3_ext is never overwritten by that run, which writes to `models/efficientnetv2_classifier/leaf_split/`. A read-only copy of v3_ext is in `model_backups/v3_ext_2026-12-11/`. To try an exported model, start the API with `CROPGUARDIAN_MODEL=<export name>`; without it the app runs v3_ext.

To deploy a trained checkpoint, export it with `tools/export_tflite.py`, which checks the TFLite output against Keras. Model files in `artifacts/` are gitignored, so copy `cropguardian_v3_ext_backbone.tflite` and `cropguardian_v3_ext_head.npz` to the board by hand.

To check the severity score against real lesion areas, outline leaves by hand with `training/v3/validate_severity.py` (`prepare`, `annotate`, `score`).

## Hardware integration

The rover runs a combined car/sensor/actuator sketch (`car_4wd_serial/car_4wd_serial.ino`) on an Arduino UNO Q. The board's own Arduino Router service owns the microcontroller's serial port exclusively and exposes it as a local TCP passthrough (`127.0.0.1:7500`), which `api/arduino_bridge.py` holds one persistent connection to for the whole backend — sensor readings (temperature, humidity, soil moisture, gas level, fan/pump state) are read continuously in a background thread, and spray/fan/movement commands are written through the same connection.

## API summary

| Endpoint | Purpose |
|---|---|
| `GET /sensors` | Latest cached sensor reading + cooldown state |
| `POST /command` | Send a raw actuator command (spray/fan) |
| `POST /analyze` | Upload a photo → full detect/classify/CADRI pipeline → spray decision |
| `POST /camera/frame`, `GET /camera/frame` | Push/pull the latest live camera frame |
| `POST /camera/analyze` | Run `/analyze`'s pipeline on the latest camera frame |
| `POST /car/move` | Manual rover movement (F/B/L/R/S/+/-) |
| `GET /warehouse/status` | Storage ventilation decision from the latest sensor reading |
| `GET /stress/current` | Abiotic Stress Index (ASI, capped at 0.6) from the last 5 days of field sensor history |
| `GET /stress/history?days=N` | Daily sensor records with inferred rain (default 7 days, max 60) |
| `GET /stress/mode`, `POST /stress/mode` | Read or set `field` / `warehouse` logging; only field readings count toward ASI |

## Running the demo

```bash
bash scripts/start_demo.sh dry     # hot, dry: the sample photos give full, moderate and no spray, plus advisories
bash scripts/start_demo.sh         # cool, humid: the same diseases get a full spray
```

Open `http://localhost:8000` and upload the photos in `demo_photos/`. Without a connected board the sensor readings are simulated (`scripts/simulate_sensors.py`). After a spray, wait 15 seconds before the next photo.

## Demoing the Abiotic Stress Index

Sensor history is stored in `data/sensor_history.db`. To show ASI without days of real logging, seed a separate demo database (`normal`, `heatwave`, `drought`, `rain` or `waterlogged`) and start the backend on it:

```bash
.venv/bin/python scripts/seed_sensor_history.py --scenario heatwave
CROPGUARDIAN_SENSOR_DEMO=1 .venv/bin/uvicorn api.main:app --port 8000
```

Rain is inferred from soil, humidity and temperature readings; no weather API is used. All ASI thresholds and weights are engineering estimates, and the soil thresholds are not calibrated.

## Notes

This project was built as an SIH prototype. Pathogen parameters in `configs/pathogen_params.json` are literature-informed estimates for a decision-support prototype, not calibrated agronomic constants from field trials.
