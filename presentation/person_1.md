# Person 1: The eyes (data, finding the leaf, naming the disease)

| | Person 1 | Person 2 | Person 3 | Person 4 |
|---|---|---|---|---|
| **Part** | **The eyes** | The evidence | The brain | The body |
| **Question answered** | **What disease is it?** | Why, how bad, and is it stress? | Is spraying worth it? | How does it run and act? |

Speaking time: about 4 minutes. You speak first, so you also introduce the project.

## 1. The simple version

Farmers often spray a whole field on a schedule, even when many plants are healthy. That costs money and puts needless chemicals on food. CropGuardian looks at a tomato leaf, works out what is wrong, and decides whether spraying is worth it.

My part is the eyes. First we find the leaf in the photo. Then we name the problem, choosing from 14 conditions or "healthy".

## 2. What to say

1. **Introduce the project (30 seconds).** "Most plant-disease apps stop at the name of the disease. Ours goes on to answer the farmer's real question: should I spray, and how much?"
2. **The data (1 minute).** "We trained on three photo collections: PlantVillage, taken in a lab; Tomato-Village, taken in India; and a Bangladesh set. Lab photos alone are not enough, because real leaves have messy backgrounds and uneven light."
3. **Finding the leaf (45 seconds).** "A small, fast model called YOLOv8n draws a box around each leaf. We cut out that box, so the next model isn't distracted by soil or sky."
4. **Naming the disease (1 minute).** "A second model, EfficientNetV2-S, looks at the cropped leaf and gives a probability for each of 15 classes."
5. **Results, honestly (45 seconds).** "We get 98% on lab photos and about 78% on field photos. Our older 10-class model got only 19.5% on those same field photos. The field figure is optimistic, and I can explain why."
6. **Hand over.** "Now we have a name. Person 2 will show why the model chose it, and how badly the leaf is affected."

## 3. How it works

**Step 1, data.** The deployed model's dataset has 21,534 training images: 15,023 from PlantVillage, 3,720 from Tomato-Village and 2,791 from Bangladesh. Some are altered copies (augmentation), which helps the model cope with variety.

**Step 2, leaf detector.** YOLOv8n was fine-tuned on 746 PlantDoc tomato images containing 2,932 marked leaves. It has one class, "tomato leaf", and keeps boxes with at least 25% confidence. A photo with several leaves gives a separate result for each.

**Step 3, classifier.** Each crop is resized to 384 × 384 pixels. EfficientNetV2-S had already learned general image features, and we retrained it for tomato leaves. This is called transfer learning.

**Step 4, making it light.** The large part of the model is exported to TensorFlow Lite and the small final part runs in plain NumPy. The app therefore doesn't need the full TensorFlow framework on a small board.

**The 15 classes**
- Sprayable diseases: Bacterial Spot, Early Blight, Late Blight, Leaf Mold, Septoria Leaf Spot, Target Spot, Cercospora Leaf Mold
- Pests: Spider Mites, Leaf Miner, Insect Damage
- Viruses: Yellow Leaf Curl, Mosaic, Spotted Wilt
- Others: Nutrient Deficiency, Healthy

## 4. Key numbers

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

## 5. How your part connects

- **Before you:** a photo arrives from the dashboard or phone camera (Person 4).
- **You produce:** the leaf crop, the disease name, its confidence and the second most likely class.
- **After you:** Person 2 uses the crop and the model's internal features. Person 3 uses the name and both confidences.

## 6. Your demo moment

Upload `1_late_blight.jpg`. Point to the disease name and the 98% confidence, then say: "This took two models: one to find the leaf, one to name the disease."

## 7. Likely questions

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

## 8. Don't say

- Don't say "98% accurate" without adding "on lab photos".
- Don't quote the 100% Bangladesh score. Its test photos are nearly identical to training photos.
- Don't say it recognises healthy field leaves reliably. It found 10 of 22.
- Don't promise results on new field leaves. The demo photos may show leaves the model has already seen.

## 9. If you want to look at the code

`src/cropguardian/inference/detector.py`, `src/cropguardian/inference/predictor.py`, `training/v3/`, `tools/build_cropguardian_v3.py`, `tools/make_leaf_split.py`
