# Person 3: The brain (risk score, cost check, safety rules)

| | Person 1 | Person 2 | Person 3 | Person 4 |
|---|---|---|---|---|
| **Part** | The eyes | The evidence | **The brain** | The body |
| **Question answered** | What disease is it? | Why, how bad, and is it stress? | **Is spraying worth it?** | How does it run and act? |

Speaking time: about 4 minutes. You follow Person 2, who has shown how bad the leaf looks.

## 1. The simple version

Finding a disease doesn't mean you should spray. Spraying costs money. If the disease is mild, or the weather doesn't suit it, the spray can cost more than the crop it saves.

My part is the brain. It works out how risky the disease is, compares that with the cost of treating it, and then chooses: no spray, light, moderate or full.

## 2. What to say

1. **The main idea (30 seconds).** "Other systems ask, 'Is there a disease?' We ask, 'Is treating it worth the money?'"
2. **The risk score (1 minute).** "We call it CADRI. It combines three things: how sure the model is, how much of the leaf is affected, and how well today's weather suits that disease."
3. **The cost check (1 minute).** "We compare it with the Economic Injury Level, the point where the damage prevented equals the cost of treatment. Below that line we don't spray."
4. **Safety rules (45 seconds).** "Some problems should never get fungicide. Insects and viruses get advice instead. If the model is unsure, it asks a person to check."
5. **Backed by research (30 seconds).** "We checked our advice against published studies and changed three things, including no longer recommending a fungicide that Indian blight strains resist."
6. **Hand over.** "The brain has decided. Person 4 shows how that decision reaches the pump and the screen."

## 3. How it works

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
- If the answer is advice-only but a blight is second with at least 20% probability, and the weather suits it, the system gives a light precautionary spray and asks for an inspection.
- Without sensor data there is no spray decision.

## 4. Key numbers (demo in "dry" mode: 36 °C, 30% humidity)

| Photo | Severity | CADRI | EIL | Decision |
|---|---|---|---|---|
| Late Blight | 39% | 19.2% | 4.4% | Full (4.3 times) |
| Early Blight | 29% | about 16% | 7.1% | Moderate (2.3 times) |
| Septoria | 14% | about 6% | 8.7% | No spray |

**Sources for the three research-backed changes** (details in `IMPROVEMENTS.md`)
- **Metalaxyl resistance:** 57 of 59 Indian isolates (Dey et al., 2018) and all 157 (Chowdappa et al., 2015) were resistant. We now suggest dimethomorph + mancozeb, used in an Indian trial (Kumar et al., 2022).
- **Wet weather:** it favours Early Blight and Septoria (UConn Extension), so waterlogging no longer lowers their risk.
- **Storage humidity:** tomatoes keep best at 90–95% (University of Maine Extension), so the fan alarm moved from 70% to 95%.

## 5. How your part connects

- **Before you:** Person 1 gives the disease and confidence. Person 2 gives severity and stress. Sensors give the weather.
- **You produce:** the decision, the reason in plain words, and treatment advice.
- **After you:** Person 4's system sends the spray command and shows the explanation.

## 6. Your demo moment

Upload `3_septoria_leaf_spot.jpg`. Say: "The disease is real and the model is sure, but spraying would cost more than it saves. So the answer is no." Then show `4_leaf_miner_field.jpg` as advice only.

## 7. Likely questions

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

## 8. Don't say

- Don't call ₹85 the "MSP" of tomato. Say "assumed market price".
- Don't say the system has been proven to save money or reduce spraying. No field trial has been done.
- Don't say the stress score caused Septoria's "no spray". It was already below the line without it.
- Don't give farmers dosages from memory. Say "follow the product label".

## 9. If you want to look at the code

`pipeline/cadri_engine.py`, `configs/pathogen_params.json`, `IMPROVEMENTS.md`, `tests/unit/test_cadri_engine.py`
