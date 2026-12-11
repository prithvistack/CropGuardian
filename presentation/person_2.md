# Person 2: The evidence (heatmap, severity, weather stress)

| | Person 1 | Person 2 | Person 3 | Person 4 |
|---|---|---|---|---|
| **Part** | The eyes | **The evidence** | The brain | The body |
| **Question answered** | What disease is it? | **Why, how bad, and is it stress?** | Is spraying worth it? | How does it run and act? |

Speaking time: about 4 minutes. You follow Person 1, who has just named the disease.

## 1. The simple version

A doctor doesn't only name an illness. They show you the X-ray, tell you how serious it is, and ask whether something else could explain it.

My part does the same for a leaf. We show where the model looked, estimate how much of the leaf is affected, and check whether recent heat, cold, drought or waterlogging could explain the damage.

## 2. What to say

1. **Why evidence matters (30 seconds).** "A farmer shouldn't have to trust a black box. So every result comes with a picture of what the model looked at."
2. **The heatmap (1 minute).** "This is called Grad-CAM. Red areas had the strongest influence on the answer. If red sits on the spots, the model is looking at the right thing."
3. **Severity (1 minute).** "Next we ask how bad it is. We outline the leaf, then measure what share of it is discoloured: yellow, brown or grey instead of healthy green."
4. **Weather stress (1 minute).** "Leaves also discolour from heat or drought, and no fungicide fixes that. We keep five days of sensor history and turn it into a stress score from 0 to 0.6."
5. **Honest limit (15 seconds).** "Severity is an estimate. We haven't yet checked it against leaves outlined by hand."
6. **Hand over.** "Now we know what it is, how bad it looks, and whether stress is involved. Person 3 turns that into a decision."

## 3. How it works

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

The total is capped at 0.6, so stress can never fully explain a disease away. Rain is worked out from the sensors (soil jumps, humid air, cooling); no weather service is used.

## 4. Key numbers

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

## 5. How your part connects

- **Before you:** Person 1 provides the cropped leaf, the disease name and the model's features.
- **You produce:** the heatmap, the affected-area percentage and the stress score.
- **After you:** Person 3 uses severity to raise the risk score and stress to lower it. Person 4 shows your two pictures on the dashboard.

## 6. Your demo moment

Stay on the Late Blight result. Point to "Grad-CAM: where the model looked", then "Affected area". Say: "The left picture explains the answer. The right one measures the damage." Then show the field-conditions card.

## 7. Likely questions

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
In the demo it is sample data. The system does record real hourly readings when a board is connected.

## 8. Don't say

- Don't say the heatmap measures severity. Older project descriptions say this, but the app now uses colour.
- Don't call severity "accurate" or "validated". Say "estimated".
- Don't say the soil limits are calibrated. They still need testing with a real probe and soil.
- Don't present the five-day history as real field data.

## 9. If you want to look at the code

`src/cropguardian/inference/gradcam.py`, `pipeline/severity.py`, `pipeline/explain.py`, `pipeline/stress_index.py`, `pipeline/sensor_history.py`
