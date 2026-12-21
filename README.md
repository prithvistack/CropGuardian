# CropGuardian AI 🌱

CropGuardian AI is a tomato leaf disease detection and monitoring system. It uses images and sensor readings to identify possible diseases, estimate how much of a leaf is affected, and decide whether spraying is needed.

The project also includes an Arduino-controlled rover for spraying, along with a separate system for monitoring storage conditions and controlling ventilation.

## Overview

The system starts with an image of a tomato plant. YOLOv8 detects individual leaves, which are then passed to an EfficientNetV2-S model for disease classification. Grad-CAM is used to see which parts of the leaf influenced the prediction, while a separate score estimates the affected area.

The classification result is considered alongside readings from the connected sensors. The spray decision is not based on disease detection alone. It also takes into account the severity estimate, model confidence, environmental conditions, and treatment costs.

## How it works

1. **Leaf Detection:** YOLOv8 detects tomato leaves in an uploaded image or camera frame and extracts them for analysis.
2. **Disease Classification:** Each leaf is passed to an EfficientNetV2-S model trained to identify 14 disease conditions and healthy leaves.
3. **Severity Estimation:** Grad-CAM highlights the parts of the leaf that influenced the prediction. A separate score estimates how much of the leaf is discoloured.
4. **Sensor Readings:** DHT22, soil moisture, and MQ135 sensors provide temperature, humidity, soil moisture, and gas readings.
5. **Spray Decision:** The CADRI/EIL engine uses the prediction, severity score, and sensor readings to choose between no spray, light spray, moderate spray, full spray, or manual inspection.
6. **Rover Control:** The backend sends commands to an Arduino UNO Q, which handles the rover's movement and spraying.

Rover Control

The rover can be driven through the website using a mobile phone, much like a remote-controlled car. The dashboard provides controls for moving it forward, backward, left, and right, as well as stopping it. The same rover is used for the spraying system.

Offline Disease Detection

The disease detection pipeline can run locally without an internet connection. Once the required models and dependencies are available on the system, images can be processed and classified without relying on an external AI service or cloud inference.

## Model Performance

The current classifier uses EfficientNetV2-S with a 384 × 384 input size and 15 classes.

| Evaluation dataset                                                            | Accuracy |
| ----------------------------------------------------------------------------- | -------: |
| PlantVillage (300 lab images)                                                 |    98.0% |
| Tomato-Village (461 images)                                                   |    78.1% |
| Selected Tomato-Village images with greater separation from training captures |    72.3% |

The model performs better on controlled lab images than on field images. The field results need to be interpreted carefully because the dataset was split by image rather than by individual leaf. This means some test images may be very similar to images used during training. Testing on more genuinely unseen field leaves is still needed.

## Other Parts of the System

Apart from the field monitoring and spraying system, there is a separate warehouse monitoring engine. It uses sensor readings and fixed thresholds to control ventilation in stored-produce areas.

The React dashboard provides the interface for the system. It includes image uploads, camera-feed analysis, sensor readings, rover controls, spray history, and a library of tomato leaf diseases.

## Tech Stack

**Machine Learning:** Python, TensorFlow, Keras, EfficientNetV2-S, YOLOv8, OpenCV

**Backend:** FastAPI, NumPy, SciPy

**Frontend:** React, Vite, Recharts

**Hardware:** Arduino UNO Q, DHT22, soil moisture sensor, MQ135, rover chassis, pump and fan actuators

## Running the Project

### Backend

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
uvicorn api.main:app --reload --port 8000
```

### Frontend

```bash
cd cropguardian
npm install
npm run dev
```

Open the local URL printed by Vite to access the dashboard.

### Production Build

```bash
cd cropguardian
npm run build
cd ..
uvicorn api.main:app --port 8000
```
