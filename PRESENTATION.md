# CropGuardian AI: presentation guide

## Who does what

This covers the software only. The hardware (sensors, pump, fan and rover) isn't working, so nobody presents it. In the demo the weather readings are simulated, and the spray decision is shown on screen; nothing is sprayed.

| Person | Part | Question they answer | Covers | Demo photos |
|---|---|---|---|---|
| Person 1 | The eyes | What disease is it? | Project introduction, training photos, finding the leaf, naming the disease | 1 (Late Blight) |
| Person 2 | The evidence | Why, how bad, and is it stress? | Heatmap, severity estimate, weather stress | Stays on 1 |
| Person 3 | The brain | Is spraying worth it? | Risk score, cost check, safety rules, research sources | 3 (Septoria), 4 (Leaf Miner) |
| Person 4 | The app | How does it all reach the farmer? | Server, dashboard, storage check, records and reports, tests, running the demo, closing | 2 (Early Blight), 5 (Spotted Wilt Virus), 6 (Healthy) |

Each person speaks for about 4 minutes.

---

## Person 1: The eyes (data, finding the leaf, naming the disease)

Speaking time: about 4 minutes. You speak first, so you also introduce the project.

### 1. The simple version

Farmers often spray a whole field on a schedule, even when many plants are healthy. That costs money and puts needless chemicals on food. CropGuardian looks at a tomato leaf, works out what is wrong, and decides whether spraying is worth it.

My part is the eyes. First we find the leaf in the photo. Then we name the problem, choosing from 14 conditions or "healthy".

### 2. What to say

1. **Introduce the project (30 seconds).** "Most plant-disease apps stop at the name of the disease. Ours goes on to answer the farmer's real question: should I spray, and how much?"
2. **The data (1 minute).** "We trained on three photo collections: PlantVillage, taken in a lab; Tomato-Village, taken in India; and a Bangladesh set. Lab photos alone are not enough, because real leaves have messy backgrounds and uneven light."
3. **Finding the leaf (45 seconds).** "A small, fast model called YOLOv8n draws a box around each leaf. We cut out that box, so the next model isn't distracted by soil or sky."
4. **Naming the disease (1 minute).** "A second model, EfficientNetV2-S, looks at the cropped leaf and gives a probability for each of 15 classes."
5. **Results, honestly (45 seconds).** "We get 98% on lab photos and about 78% on field photos. Our older 10-class model got only 19.5% on those same field photos. The field figure is optimistic, and I can explain why."
6. **Hand over.** "Now we have a name. Person 2 will show why the model chose it, and how badly the leaf is affected."

### 3. How it works

**Step 1, data.** The deployed model's dataset has 21,534 training images: 15,023 from PlantVillage, 3,720 from Tomato-Village and 2,791 from Bangladesh. Some are altered copies (augmentation), which helps the model cope with variety.

**Step 2, leaf detector.** YOLOv8n was fine-tuned on 746 PlantDoc tomato images containing 2,932 marked leaves. It has one class, "tomato leaf", and keeps boxes with at least 25% confidence. A photo with several leaves gives a separate result for each.

**Step 3, classifier.** Each crop is resized to 384 × 384 pixels. EfficientNetV2-S had already learned general image features, and we retrained it for tomato leaves. This is called transfer learning.

**Step 4, making it light.** The large part of the model is exported to TensorFlow Lite and the small final part runs in plain NumPy. The app therefore doesn't need the full TensorFlow framework on a small computer.

**The 15 classes**
- Sprayable diseases: Bacterial Spot, Early Blight, Late Blight, Leaf Mold, Septoria Leaf Spot, Target Spot, Cercospora Leaf Mold
- Pests: Spider Mites, Leaf Miner, Insect Damage
- Viruses: Yellow Leaf Curl, Mosaic, Spotted Wilt
- Others: Nutrient Deficiency, Healthy

### 4. Key numbers

| Fact | Value |
|---|---|
| Lab accuracy (300 PlantVillage photos) | 98.0% |
| Field accuracy (461 Tomato-Village photos) | about 78% |
| Old 10-class model on the same field photos | 19.5% |
| Field accuracy on the 65 cleaner test photos | 72.3% |
| Field Late Blight recognised | 63 of 92 |
| Field Early Blight recognised | 33 of 50 |
| Healthy field leaves recognised | 10 of 22 |
| Leaf detector, best epoch (mAP50) | 0.74 |

mAP50 measures how well the predicted boxes match hand-drawn ones; 1.0 is perfect.

**Sources:** the PlantVillage, Tomato-Village, Bangladesh and PlantDoc datasets. Scores are in `README.md`.

### 5. How your part connects

- **Before you:** a photo arrives from the dashboard (Person 4).
- **You produce:** the leaf crop, the disease name, its confidence and the second most likely class.
- **After you:** Person 2 uses the crop and the model's internal features. Person 3 uses the name and both confidences.

### 6. Your demo moment

Upload `1_late_blight.jpg`. Point to the disease name and the 98% confidence, then say: "This took two models: one to find the leaf, one to name the disease."

### 7. Likely questions

**Why two models instead of one?**
Each does one job. Cropping removes most of the background. To be honest, on our field test the uncropped photos scored higher (about 86% against 78%), so improving the cropping step is future work.

**Why is the field score "optimistic"?**
The photos were split one by one, not leaf by leaf. Some test photos show a leaf that also appears in training: 282 of the 461 were taken in the same second as a training photo of the same class.

**What are you doing about that?**
We have prepared a new dataset in which no known field leaf appears in two splits. The retrain is the next step and hasn't been done yet.

**Why EfficientNetV2-S?**
It is accurate for its size, about 21 million parameters, so it suits a small device better than a very large model.

**What does it confuse most?**
Late Blight with Spotted Wilt Virus: 13 field photos. Person 3 will explain the safety rule that helps with this.

**Does it work on other crops?**
No. It is trained only on tomato leaves.

**What if there is no leaf in the photo?**
The app reports that no leaf was detected and makes no decision.

### 8. Don't say

- Don't say "98% accurate" without adding "on lab photos".
- Don't quote the 100% Bangladesh score. Its test photos are nearly identical to training photos.
- Don't say it recognises healthy field leaves reliably. It found 10 of 22.
- Don't promise results on new field leaves. The demo photos may show leaves the model has already seen.

### 9. If you want to look at the code

`src/cropguardian/inference/detector.py`, `src/cropguardian/inference/predictor.py`, `training/v3/`, `tools/build_cropguardian_v3.py`, `tools/make_leaf_split.py`

---

## Person 2: The evidence (heatmap, severity, weather stress)

Speaking time: about 4 minutes. You follow Person 1, who has just named the disease.

### 1. The simple version

A doctor doesn't only name an illness. They show you the X-ray, tell you how serious it is, and ask whether something else could explain it.

My part does the same for a leaf. We show where the model looked, estimate how much of the leaf is affected, and check whether recent heat, cold, drought or waterlogging could explain the damage.

### 2. What to say

1. **Why evidence matters (30 seconds).** "A farmer shouldn't have to trust a black box. So every result comes with a picture of what the model looked at."
2. **The heatmap (1 minute).** "This is called Grad-CAM. Red areas had the strongest influence on the answer. If red sits on the spots, the model is looking at the right thing."
3. **Severity (1 minute).** "Next we ask how bad it is. We outline the leaf, then measure what share of it is discoloured: yellow, brown or grey instead of healthy green."
4. **Weather stress (1 minute).** "Leaves also discolour from heat or drought, and no fungicide fixes that. We keep five days of weather history and turn it into a stress score from 0 to 0.6."
5. **Honest limit (15 seconds).** "Severity is an estimate. We haven't yet checked it against leaves outlined by hand."
6. **Hand over.** "Now we know what it is, how bad it looks, and whether stress is involved. Person 3 turns that into a decision."

### 3. How it works

**Grad-CAM.** The classifier's last layers hold a small map of features. Grad-CAM works out how strongly each feature pushed the model towards its answer, then draws the result over the leaf. TensorFlow Lite can't do this calculation, so we worked out the maths by hand for the final layers. It was checked against the standard TensorFlow version, and the heatmaps matched almost perfectly.

**Severity, in three steps**
1. Outline the leaf, using its green colour. On a plain background, anything that differs from the background also counts, so dead brown leaves are included.
2. Mark the pixels inside the outline that are not healthy green. Deep shadow and glare are ignored.
3. Divide: discoloured area ÷ leaf area.

**Why the heatmap doesn't set severity.** An earlier version counted only damage inside the heatmap. The model often looks at just part of a lesion, so badly damaged leaves scored far too low. Colour now measures the damage, and the heatmap explains the answer.

**Abiotic Stress Index (ASI).** "Abiotic" means not caused by a living thing. We count the stressful hours in the last 5 days:

| Stress | Counted when | Largest share |
|---|---|---|
| Heat | above 35 °C | 0.35 |
| Drought | soil moisture below 25% | 0.30 |
| Waterlogging | soil above 85%, or above 70% soon after rain | 0.25 |
| Cold | below 10 °C | 0.10 |

The total is capped at 0.6, so stress can never fully explain a disease away. Rain is worked out from the readings themselves (soil jumps, humid air, cooling); no weather service is used.

### 4. Key numbers

| Fact | Value |
|---|---|
| Late Blight demo photo, area affected | 39% |
| Early Blight demo photo | 29% |
| Septoria demo photo | 14% |
| Field Late Blight, 15 photos, old → new method | 16% → 56% |
| Bangladesh Late Blight, 15 photos, old → new | 34% → 53% |
| Discolouration measured on healthy leaves | 3–5% |
| Stress score in the "dry" demo | 0.35 (about 45 hours above 35 °C; read the exact number off the screen, it changes with the start time) |

**Source:** Grad-CAM is a published method (Selvaraju et al., 2017). The stress thresholds and weights are our own engineering estimates.

### 5. How your part connects

- **Before you:** Person 1 provides the cropped leaf, the disease name and the model's features.
- **You produce:** the heatmap, the affected-area percentage and the stress score.
- **After you:** Person 3 uses severity to raise the risk score and stress to lower it. Person 4 shows your two pictures on the dashboard.

### 6. Your demo moment

Stay on the Late Blight result. Point to "Grad-CAM: where the model looked", then "Affected area". Say: "The left picture explains the answer. The right one measures the damage." Then show the field-conditions card.

### 7. Likely questions

**Does the heatmap prove the model is right?**
No. It shows what influenced the answer. It is useful for spotting mistakes, such as the model looking at the background.

**Does it always line up with the disease?**
On our demo photos it lands on or near the damage. On many other photos the match is looser.

**How accurate is the severity figure?**
We don't know yet. We have built a tool to compare it with hand-outlined leaves, but that check isn't finished. Treat it as an estimate.

**Why use colour and not another AI model?**
A second model would need thousands of hand-outlined leaves. Colour is simple, fast and easy to explain.

**Can colour be fooled?**
Yes. Unusual light, or several overlapping leaves in one crop, can inflate the result.

**Why do healthy leaves show 3–5%?**
Small colour differences and edges. Healthy leaves are never sprayed, so this doesn't matter in practice.

**Is the stress history real?**
In the demo it is sample data. The software stores hourly readings, but our sensor hardware isn't working yet, so there is no real field history.

### 8. Don't say

- Don't say the heatmap measures severity. Older project descriptions say this, but the app now uses colour.
- Don't call severity "accurate" or "validated". Say "estimated".
- Don't say the soil limits are calibrated. They still need testing with a real probe and soil.
- Don't present the five-day history as real field data.

### 9. If you want to look at the code

`src/cropguardian/inference/gradcam.py`, `pipeline/severity.py`, `pipeline/explain.py`, `pipeline/stress_index.py`, `pipeline/sensor_history.py`

---

## Person 3: The brain (risk score, cost check, safety rules)

Speaking time: about 4 minutes. You follow Person 2, who has shown how bad the leaf looks.

### 1. The simple version

Finding a disease doesn't mean you should spray. Spraying costs money. If the disease is mild, or the weather doesn't suit it, the spray can cost more than the crop it saves.

My part is the brain. It works out how risky the disease is, compares that with the cost of treating it, and then chooses: no spray, light, moderate or full.

### 2. What to say

1. **The main idea (30 seconds).** "Other systems ask, 'Is there a disease?' We ask, 'Is treating it worth the money?'"
2. **The risk score (1 minute).** "We call it CADRI. It combines three things: how sure the model is, how much of the leaf is affected, and how well today's weather suits that disease."
3. **The cost check (1 minute).** "We compare it with the Economic Injury Level, the point where the damage prevented equals the cost of treatment. Below that line we don't spray."
4. **Safety rules (45 seconds).** "Some problems should never get fungicide. Insects and viruses get advice instead. If the model is unsure, it asks a person to check."
5. **Backed by research (30 seconds).** "We checked our advice against published studies and changed three things, including no longer recommending a fungicide that Indian blight strains resist."
6. **Hand over.** "The brain has decided. Person 4 shows how that decision reaches the farmer."

### 3. How it works

**Weather match, Er (0 to 1).** Each disease has a preferred temperature, humidity, soil moisture and air reading. The closer today's values are, the nearer Er gets to 1. Late Blight, for example, prefers about 18 °C and 92% humidity.

**Risk score**

> CADRI = confidence × (half of severity + half of Er)

If stress is present, the score is lowered a little. A clear Early or Late Blight (80% confidence or more) is never lowered, because missing it is too costly.

**Cost line**

> EIL = treatment cost ÷ (crop value per plant × damage factor × treatment effectiveness)

We assume ₹5 to treat a plant, ₹85 per kg and 2 kg per plant, so each plant is worth ₹170.

**Choosing the level**

| CADRI compared with EIL | Decision |
|---|---|
| Not above it | No spray |
| Above it, up to 1.5 times | Light |
| 1.5 to 2.5 times | Moderate |
| 2.5 times or more | Full |

**Safety rules**
- Seven classes (pests, viruses, nutrient deficiency) give advice only.
- If confidence is under 60% **and** the top two answers are within 25 points, a person must inspect the plant.
- If the answer is advice-only but a blight is second with at least 20% probability, and the weather suits it, the system recommends a light precautionary spray and asks for an inspection.
- Without weather readings there is no spray decision.

### 4. Key numbers (demo in "dry" mode: 36 °C, 30% humidity)

| Photo | Severity | CADRI | EIL | Decision |
|---|---|---|---|---|
| Late Blight | 39% | 19.2% | 4.4% | Full (4.3 times) |
| Early Blight | 29% | about 16% | 7.1% | Moderate (2.3 times) |
| Septoria | 14% | about 6% | 8.7% | No spray |

**Sources for the three research-backed changes** (details in `IMPROVEMENTS.md`)
- **Metalaxyl resistance:** 57 of 59 Indian isolates (Dey et al., 2018) and all 157 (Chowdappa et al., 2015) were resistant. We now suggest dimethomorph + mancozeb, used in an Indian trial (Kumar et al., 2022).
- **Wet weather:** it favours Early Blight and Septoria (UConn Extension), so waterlogging no longer lowers their risk.
- **Storage humidity:** tomatoes keep best at 90–95% (University of Maine Extension), so the storage alert moved from 70% to 95%.

### 5. How your part connects

- **Before you:** Person 1 gives the disease and confidence. Person 2 gives severity and stress. The weather readings come from the app (simulated in the demo).
- **You produce:** the decision, the reason in plain words, and treatment advice.
- **After you:** Person 4's app shows the decision and the explanation to the farmer.

### 6. Your demo moment

Upload `3_septoria_leaf_spot.jpg`. Say: "The disease is real and the model is sure, but spraying would cost more than it saves. So the answer is no." Then show `4_leaf_miner_field.jpg` as advice only.

### 7. Likely questions

**Where does ₹85 per kg come from?**
It is our assumed market price, not an official rate. Real prices change often, so it should be set locally.

**Is the ₹5 treatment cost realistic?**
It is also an assumption. Cost and price together set the spray line, so both need local figures before real use.

**Where do the disease settings come from?**
They are estimates based on plant-disease literature. They have not been tuned with field trials.

**Why give severity and weather equal weight?**
It is a simple starting point that can be changed. Field data would help choose a better balance.

**Is CADRI a standard formula?**
CADRI is our own score. The Economic Injury Level is an established idea in pest management.

**Why spray at all if the model isn't certain?**
Only for a possible blight in weather that suits it. On test photos this rule could catch up to 10 of 37 missed blights, with 10 unnecessary light sprays.

**Did the research changes make it more accurate?**
They make the advice agree with published evidence. We haven't measured better results in a field.

### 8. Don't say

- Don't call ₹85 the "MSP" of tomato. Say "assumed market price".
- Don't say the system has been proven to save money or reduce spraying. No field trial has been done.
- Don't say the stress score caused Septoria's "no spray". It was already below the line without it.
- Don't give farmers dosages from memory. Say "follow the product label".

### 9. If you want to look at the code

`pipeline/cadri_engine.py`, `configs/pathogen_params.json`, `IMPROVEMENTS.md`, `tests/unit/test_cadri_engine.py`

---

## Person 4: The app (server, dashboard, records, demo)

Speaking time: about 4 minutes. You speak last, so you also run the demo and close.

### 1. The simple version

Eyes and a brain are no use if the farmer never sees the answer. My part is the app that joins everything together: the server that runs each step in order, and the dashboard where the farmer uploads a photo and reads the result.

You upload a photo and, usually within a second or two, the dashboard shows the disease, the proof, the decision and the reason.

### 2. What to say

1. **The whole journey (45 seconds).** "A photo goes from the dashboard to our server. The server finds the leaves, names the disease, measures severity and stress, makes the decision and sends everything back in one reply."
2. **The dashboard (1 minute).** "The farmer sees the disease, the heatmap, how much of the leaf is affected, the decision and the reason in plain words, all on one screen."
3. **Built to fail safely (45 seconds).** "If weather readings are missing, the app still names the disease but makes no spray decision. After a spray decision it waits 10 to 15 seconds, so one photo can't trigger two sprays."
4. **After harvest and records (30 seconds).** "The same app has a storage check for picked tomatoes, and it logs each spray decision and advisory so they can be reviewed later."
5. **Testing (30 seconds).** "We have 242 automated tests, so a change in one part is less likely to break another unnoticed."
6. **Close.** "CropGuardian names the disease, shows its evidence, checks the cost, and only then recommends action. The next steps are retraining on separated leaves, getting the hardware working, and testing in a real field."

### 3. How it works

**Server.** It is written in Python with FastAPI. It also serves the dashboard, so everything runs from one address. The main request is `/analyze`: photo in, full result out. Analysis runs on the laptop itself, with no internet needed.

**One photo, several leaves.** The server checks each leaf the detector finds. If they disagree, the most urgent decision wins.

**Weather input.** The decision needs temperature, humidity, soil moisture and air readings. With the hardware not working, the demo uses simulated readings, and the start script says so. Stress history comes through the `/stress` requests.

**Storage check.** A software rule for stored tomatoes flags a problem above 25 °C, above 95% humidity, or when the air reading is above 60.

**Dashboard.** It is built with React. The main screens are Home, Disease Detection, Storage Monitoring, Spraying History, Disease Library and Reports.

**Event log.** Each spray decision or advisory is written to a file. "No spray" results are shown on screen but not written to that file.

### 4. Key numbers

| Fact | Value |
|---|---|
| First photo after starting | about 2 seconds |
| Later photos | under half a second, on our laptop |
| Wait after light / moderate / full decision | 10 / 12 / 15 seconds |
| Weather history kept | 14 days hourly, 60 days daily |
| Automated tests passing | 242 |

**Source for the storage limit:** University of Maine Extension Bulletin #4135, based on a USDA handbook, recommends 90–95% humidity for tomatoes.

### 5. How your part connects

- **Before you:** you deliver the photo to Person 1 and the weather readings to Persons 2 and 3.
- **You receive:** the name, pictures, severity, stress score and decision.
- **You produce:** the screen the farmer sees, and the record of sprays and advisories.

### 6. Your demo moment

Start the app before the presentation, from the project folder on the demo laptop:

```
bash scripts/start_demo.sh dry
```

Open http://localhost:8000; the start script prints the password. The photos are in `demo_photos/`. Person 1 shows photo 1 and Person 3 shows photos 3 and 4. You show photo 2 (moderate spray), then 5 (virus, advice only) and 6 (healthy). **Wait 15 seconds after each spray decision**, or you will see "Spray skipped". Upload one photo beforehand, so the first result isn't slow.

A fresh download from GitHub can't run the demo, because the model files are too large to include.

### 7. Likely questions

**Are these weather readings live?**
No. They are simulated, because our sensor hardware isn't working yet. The software is written to take real readings once it is.

**Does anything actually spray?**
Not in this demo. The app makes and records the decision; acting on it needs the hardware.

**What if the internet goes down?**
Analysis runs on the local machine, so it doesn't need the internet.

**Is it secure?**
The password is only a demo gate. The server trusts its local network, so real use would need proper logins.

**Could it run on a phone or small computer?**
The model was exported in a lighter form with that in mind, but our speed figures come from a laptop, so don't quote them for anything else.

**Why does storage show an alert in the dry demo?**
The field and storage screens share one set of readings, and the simulated 36 °C is above the 25 °C storage limit.

### 8. Don't say

- Don't say the hardware works or that anything was sprayed. The history screen says "full spray executed" and the tank level drops, but in the demo that is only a simulation.
- Don't present the home activity feed, notifications or spray history as real. They start with sample entries.
- Don't say light, moderate and full release different amounts. That needs the hardware.
- Don't claim the simulated readings come from a field.
- Don't upload random photos from the audience. Use the six demo photos.

### 9. If you want to look at the code

`api/main.py`, `cropguardian/src/App.jsx`, `pipeline/warehouse_engine.py`, `pipeline/sensor_history.py`, `scripts/start_demo.sh`
