# Paper-backed improvements (compared with tag `demo-ready-2026-12-11`)

Only changes with a source that was opened and read are included. No training was run.

| Change | Before | After | Source |
|---|---|---|---|
| Late Blight advice | Recommended metalaxyl + mancozeb | Recommends dimethomorph + mancozeb and warns about metalaxyl resistance | [Dey et al. 2018, Sci Rep 8:4429](https://pmc.ncbi.nlm.nih.gov/articles/PMC5849725): 57 of 59 eastern/north-eastern Indian isolates (19 from tomato) were metalaxyl resistant. [Chowdappa et al. 2015, Plant Pathology 64:191-199](https://agris.fao.org/search/en/records/65deb0f64c5aef494fdd58b9) (abstract read): all 157 South Indian isolates (94 from tomato) were. [Kumar et al. 2022, J. Hortic. Sci. 17(2)](https://www.redalyc.org/journal/5770/577073682013/html): ICAR-IIHR sprayed dimethomorph + mancozeb, among others, and states a label claim for tomato in India. It did not compare products. |
| Stress discount, Early Blight and Septoria | Waterlogging hours lowered the disease risk score | Waterlogging is left out for these two; heat, cold and drought still count | [UConn Extension IPM, Forecasting Models to Time Tomato Fungicides](https://ipm.cahnr.uconn.edu/forecasting-models-to-time-tomato-fugicides): both diseases are favoured by wet weather and long leaf wetness; spray every 7 days when wet, 14 when dry. |
| Storage humidity alarm | Fan on above 70% | Fan on above 95% | [Univ. of Maine Extension Bulletin #4135](https://extension.umaine.edu/publications/?p=3892), based on USDA Agriculture Handbook 66: store tomatoes at 90-95% RH. Using the top of that range as the alarm point is our choice. |

## Measured difference

- Tests: 236 pass before, 242 pass after (6 new). The old-engine snapshot test now allows the new Late Blight sentence.
- 960 simulated cases (5 diseases, 4 weather histories). After rain or waterlogging, 22 of 48 Septoria cases and 14 of 48 Early Blight cases move up one spray level. Nothing else changes: not the other three diseases, nor the heatwave and normal histories.
- Storage fan at 74%, 85% and 92% humidity: on before, off after. At 97% it is on in both.

These show the changed behaviour, not better field accuracy; that needs field trials.

## Considered and not changed

- **Temperature scaling** ([Guo et al. 2017](https://ar5iv.labs.arxiv.org/html/1706.04599)): the model is overconfident on Tomato-Village field photos (84% average confidence, 78% correct). Scaling fitted on half of them cut calibration error from 0.08 to 0.06 on the other half and flagged 45% of mistakes instead of 37%, but made lab and Bangladesh photos slightly worse. Those photos also overlap with training leaves. Revisit after the leaf-split retrain.
- **Target Spot strobilurin advice** and **the tomato "MSP" price**: no source could be opened, so nothing was changed.
