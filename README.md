# Reimplementation, critical evaluation and improvement: mapping Antarctic landlocked lake open water (LLOW)

**Paper reproduced.** Jiang, A., Meng, X., Huang, Y., and Shi, G.: Using deep learning and multi-source remote sensing
images to map landlocked lakes in Antarctica, *The Cryosphere*, 18, 5347–5364, https://doi.org/10.5194/tc-18-5347-2024, 2024.

This repository does four things:
* re-implements the paper's workflow from scratch, on the same satellite archives and study areas;
* evaluates it under the paper's own protocol and under a strict, leakage-free protocol;
* diagnoses its weaknesses;
* tests a pre-registered improvement.

**Every number below comes from one full Kaggle GPU run** of [`LLOW_UNet_RF_Antarctica_Kaggle.ipynb`](LLOW_UNet_RF_Antarctica_Kaggle.ipynb)
(executed, with outputs; total runtime 4.39 h), whose outputs are in `results/` and `figures/`. The tables are generated
from `results/` by `code/make_tables.py`; the full set is in [`results/tables.md`](results/tables.md). 

> The authors released neither code nor labels: no repository or Papers-with-Code entry was found. All scores here are measured against **our own reference labels**,
> derived from Sentinel-2 with a fixed rule (see [`results/DATA_reference.md`](results/DATA_reference.md)). Differences
> from the paper's numbers therefore mix method effects with label differences.

---
 
## What this project contains
 
The work has three parts:
 
| Part | What it is | Where |
|---|---|---|
| **1. Reimplementation** | The paper's full workflow rebuilt from scratch: U-Net land cover on Landsat → BFS landlocked filter → potential LLOW mask → random forest (RF) on Sentinel-1; plus the paper's time series and degree-day analysis. It is evaluated with the **paper's own protocol**, so the numbers are comparable with the paper's. | §3.1, §5 |
| **2. Critical evaluation** | Checks the paper does not do: a **strict, leakage-free protocol**, a training-free Otsu baseline, oracle ceilings (perfect water detection), a whole-area check and bootstrap confidence intervals. | §3.2, §5 |
| **3. Improvement (S1)** | One pre-registered change: the paper's random forest is replaced by an **Otsu threshold recomputed on every Sentinel-1 scene**, inside the paper's potential mask. The G, R and H variants are *ablations* of S1, not separate improvements. | §3.3, §5.2 |
 

## 1. Key findings

**T2. Headline: SAR LLOW identification, 37 patches, all areas pooled**

| protocol   | method                                              |   acc |   precision |   recall |   F1_LLOW |   mIoU |   patches |
|:-----------|:----------------------------------------------------|------:|------------:|---------:|----------:|-------:|----------:|
| paper      | Paper method (RF on HH + angle, AND potential mask) | 0.980 |       0.610 |    0.070 |     0.126 |  0.523 |        37 |
| paper      | Otsu per patch AND potential mask (baseline)        | 0.972 |       0.274 |    0.216 |     0.242 |  0.554 |        37 |
| paper      | **S1 improvement** (per-scene Otsu replaces the RF) | 0.974 |       0.301 |    0.189 |     0.233 |  0.553 |        37 |
| paper      | R4 (S1 + capped seeded growth)                      | 0.973 |       0.298 |    0.206 |     0.243 |  0.556 |        37 |
| paper      | H+ (calibrated RF, pooled)                          | 0.977 |       0.471 |    0.840 |     0.604 |  0.704 |        37 |
| strict     | Paper method (RF on HH + angle, AND potential mask) | 0.977 |       0.146 |    0.023 |     0.040 |  0.498 |        37 |
| strict     | Otsu per patch AND potential mask (baseline)        | 0.953 |       0.248 |    0.606 |     0.352 |  0.583 |        37 |
| strict     | **S1 improvement** (per-scene Otsu replaces the RF) | 0.961 |       0.284 |    0.570 |     0.379 |  0.597 |        37 |
| strict     | R4 (S1 + capped seeded growth)                      | 0.961 |       0.289 |    0.586 |     0.387 |  0.600 |        37 |
| strict     | H+ (calibrated RF, pooled)                          | 0.945 |       0.172 |    0.421 |     0.244 |  0.542 |        37 |


1. **The reimplementation does not reach the paper's reported accuracy, even under the paper's own protocol.**
   * The paper reports F1 0.89 / mIoU 0.81 for LLOW and F1 0.90 / mIoU 0.82 for the U-Net.
   * Against our labels: LLOW F1 0.126 / mIoU 0.523, and U-Net water F1 0.579 / mIoU 0.742.
   * Overall accuracy (0.980) looks paper-like but is uninformative: LLOW is only 68,270 of 3,256,789 labelled pixels
     (2.1 %) in the 37 test patches.
2. **The paper's evaluation leaks.**
   * *U-Net:* the 23 patches are augmented ×20 *before* the random 80/20 split, so **100 %** of validation samples have an
     augmented copy of the same patch in training. Water F1 falls from 0.579 to 0.178 on unseen patches and to 0.049 on
     an unseen study area.
   * *SAR model:* the random forest (RF) is trained on random points from the same 46 patches it is scored on (paper
     Sect. 2.2), and the potential-LLOW mask is built from Landsat scenes of the test year.
   * *Effect:* holding out the test year cuts the paper method from F1 0.126 to **0.040**.
3. **Diagnosis.** The paper's per-area RF on absolute HH backscatter does not transfer to an unseen year: strict recall
   is 0.023. A threshold recomputed on each scene does transfer: Otsu per patch inside the same mask scores F1 0.352.
4. **Improvement S1 (pre-registered) beats the paper method on unseen years.**
   * *Method:* replace the RF with an Otsu threshold recomputed on every Sentinel-1 scene (whole scene), applied inside
     the paper's potential mask.
   * *Strict F1:* **0.379 vs 0.040**, paired-bootstrap difference **+0.339 [0.098, 0.543]**.
   * *Paper protocol:* 0.233 vs 0.126, difference +0.106 [0.050, 0.191].
   * *Against the per-patch Otsu baseline:* +0.027 [−0.005, 0.059] (strict), a near-tie. S1 is the version of that
     baseline usable on whole scenes, because it does not need lake-centred patches.
5. **Limitation of the improvement: whole-area area estimates.** On lake-centred patches S1 wins. Over whole study areas,
   however, it over-estimates LLOW wherever the potential mask is much larger than the lakes:
   * Larsemann Hills: median 3.719 km² vs reference 0.026 km²;
   * Vestfold Hills: 45.688 km² vs 3.006 km²;
   * total over the 15 labelled dates: 192.6 km² vs 17.8 km².

   In Schirmacher Oasis, where the mask is tight, S1 is far better than the paper method: 0.441 km² vs reference
   0.967 km², against 0.030 km² for the paper method. S1 inherits the precision of the paper's U-Net/BFS mask; the
   paper's RF hides the mask's errors by predicting almost nothing.

---

## 2. Repository layout

```
LLOW_Antarctica_reimplementation/
├── code/
│   ├── llow/                 the package exactly as executed in the Kaggle run
│   │   ├── data.py           STAC search + loading (Landsat C2 L2, S1 RTC, S2 L2A, COP-DEM) on an EPSG:3031 grid
│   │   ├── fetch.py          parallel download + per-year caching
│   │   ├── labels.py         S2 reference labels, rock domain, sea mask, the paper's BFS landlocked filter
│   │   ├── unet.py           residual U-Net of paper Fig. 3
│   │   ├── pipeline.py       tiled 1024-px inference, potential mask, Otsu / Kittler-Illingworth thresholds
│   │   ├── metrics.py        paper Eqs. (1)-(5)
│   │   ├── experiment.py     protocols, paper method, S1 + ablations, oracles, bootstrap, time series, degree days
│   │   └── figures.py
│   ├── make_tables.py        regenerates results/tables.md from results/
│   ├── build_notebook.py     regenerates an unexecuted copy of the notebook from code/llow/
│   └── requirements.txt
├── figures/                  the 9 figures written by the run
├── results/                  every CSV/JSON written by the run, plus
│   ├── tables.md                       all result tables (generated)
│   ├── strengths_weaknesses_report.pdf 2-page report (+ .md source)
│   └── DATA_reference.md               data sources, study areas, reference-label rule
├── LLOW_UNet_RF_Antarctica_Kaggle.ipynb   executed Kaggle notebook (with outputs)
└── README.md
```

## 3. Method

**Paper workflow (paper Fig. 2), re-implemented.**
1. A residual U-Net (Fig. 3: 4 levels, 64–1024 channels) classifies Landsat 8/9 OLI bands 1–7 into ice / open water / rock.
   It is trained on 23 patches (sides 30–200 px), each augmented ×20: 23 × 21 = 483 samples, split 80/20. Inference uses
   300 × 300 tiles resampled to 1024 × 1024, keeping the central 250 × 250.
2. A breadth-first search (BFS) from the image border through non-rock pixels removes the sea, the ice sheet and glacier
   lakes. A pixel that is LLOW in ≥ 2 Landsat scenes (2014–2022) forms the **potential LLOW mask** (10 m, 20 m buffer).
3. A random forest on Sentinel-1 HH backscatter (dB) and incidence angle detects open water. LLOW = RF water AND
   potential mask. One RF per study area.

**Improvement S1 (pre-registered primary method).** Steps 1–2 are unchanged. Step 3 replaces the RF with an Otsu
threshold computed on the whole Sentinel-1 scene for every acquisition: water = HH < threshold, AND potential mask.
* *Why:* open-water backscatter shifts between years with wind and floating ice (paper Sect. 6), so a classifier fitted on
  two years does not transfer, whereas a threshold recomputed per scene adapts.
* *No training:* S1 cannot overfit the few labelled years.
* *How it was chosen:* before this run, on small CPU tests (Sentinel-2 land cover in place of the U-Net, two different
  patch sets, a whole-area check), by a rule fixed in advance. Among methods that beat the paper method on both patch
  sets, take the best whole-area F1; ties go to the simpler method.

**Ablations of the improvement** (were extra components worth it?):
* **G:** thresholds inside the hard mask (G0) or a 300 m zone around a multi-temporal Landsat mask (G1/G2,
  Otsu / Kittler–Illingworth), each optionally with a temporal majority vote over passes within ±7 days (…T).
* **R:** seeded region growing. Seeds are threshold water inside the hard mask; the method then adds connected
  zone water, capped at 4× the seed area (R1–R4) or uncapped (R4u).
* **H / H+:** an RF on threshold-relative features with class balancing, and a decision threshold calibrated on held-out
  *training* years; per area (H) or pooled over areas (H+).

**Comparison methods:** the paper's RF without the mask; Otsu with and without the mask; spectral-threshold land cover
(tuned on training patches only); and oracles (perfect water AND each mask; the 30 m resolution limit).

**Two evaluation protocols.**
* *Paper:* U-Net patches augmented, then randomly split 80/20. The RF is trained on random 80 % of 10 % of the pixels of
  all SAR patches and scored on the same patches. The potential mask is built from all years.
* *Strict:*
  * U-Net: patch-level 5-fold split, and leave one study area out.
  * SAR: leave one year out per area (SO, with one year, uses leave one date out).
  * The potential mask excludes the test year and uses the U-Net that never saw the area.

## 4. Assumptions and unstated details

| Detail not given in the paper | Our choice |
|---|---|
| Code, labels, patch locations, study-area boundaries | Not released → S2-derived labels; boxes around the paper's centre coordinates (CWM 10×8 km, LH 24×10, VH 24×24, SO 18×6) |
| Landsat collection | Collection 1 is retired and Landsat 9 never had C1 → Landsat C2 Level-2 surface reflectance |
| SAR processing | SNAP not reproduced → Planetary Computer `sentinel-1-rtc` γ0 (HH, descending); incidence angle from GRD annotation XML |
| U-Net loss / optimiser / lr / epochs / batch | Cross-entropy with √(inverse class frequency) weights, Adam 1e-4, 60 epochs, batch 4, mixed precision |
| Training input size (patches are 30–200 px) | Every (augmented) patch resized to 256 × 256 (nearest) |
| LeakyReLU slope, upsampling | 0.01, transposed convolution |
| BFS connectivity, cloud handling | 8-connected from the image border; clouds passable, never LLOW |
| RF hyper-parameters | 500 trees, min_samples_leaf 2 (paper RF); 200 trees for H/H+; ≤ 200,000 training points |
| Which F1 / which classes in mIoU | Both reported: F1 of the LLOW/water class and macro-F1; mIoU over all classes incl. background |
| "Closest dates" for SAR labels | S1–S2 within ±1 day (→ 37 patches from 2019–2021, not 46); Landsat–S2 within ±3 days for U-Net labels |
| Rule for discarding "underestimated" scenes | Area < 50 % of the rolling median of its 2 + 2 neighbours (same season) |
| NDD start date | 1 November (R² is unaffected by the start date) |
| Temperature | ERA5-Land via the Open-Meteo archive for all four areas (paper: stations for LH and VH) |
| "Detailed polygon" study-area mask | Not available → not applied |

## 5. Results (from `results/`)

### 5.1 Landsat land cover (U-Net)
**T3. Landsat land cover (U-Net and baselines)**

| protocol   | split (mean over folds/areas)   | method                                    |   acc |   F1_water |   F1_macro |   mIoU |
|:-----------|:--------------------------------|:------------------------------------------|------:|-----------:|-----------:|-------:|
| paper      | augment-then-split 80/20        | DIAGNOSTIC label rule on Landsat (+slope) | 0.806 |      0.067 |      0.561 |  0.464 |
| paper      | augment-then-split 80/20        | Spectral threshold (tuned)                | 0.816 |      0.075 |      0.570 |  0.474 |
| paper      | augment-then-split 80/20        | U-Net (paper)                             | 0.949 |      0.579 |      0.828 |  0.742 |
| strict     | leave-area-out                  | DIAGNOSTIC label rule on Landsat (+slope) | 0.765 |      0.047 |      0.479 |  0.383 |
| strict     | leave-area-out                  | Spectral threshold (tuned)                | 0.773 |      0.045 |      0.493 |  0.394 |
| strict     | leave-area-out                  | U-Net (paper)                             | 0.891 |      0.049 |      0.575 |  0.504 |
| strict     | patch-split                     | DIAGNOSTIC label rule on Landsat (+slope) | 0.807 |      0.062 |      0.529 |  0.441 |
| strict     | patch-split                     | Spectral threshold (tuned)                | 0.820 |      0.074 |      0.546 |  0.457 |
| strict     | patch-split                     | U-Net (paper)                             | 0.934 |      0.178 |      0.670 |  0.602 |

**T3b. U-Net, leave-one-area-out detail**

| split              | method                                    |   acc |   F1_water |   mIoU |
|:-------------------|:------------------------------------------|------:|-----------:|-------:|
| leave-area-out:CWM | U-Net (paper)                             | 0.866 |      0.020 |  0.508 |
| leave-area-out:CWM | Spectral threshold (tuned)                | 0.716 |      0.017 |  0.381 |
| leave-area-out:CWM | DIAGNOSTIC label rule on Landsat (+slope) | 0.713 |      0.020 |  0.380 |
| leave-area-out:LH  | U-Net (paper)                             | 0.897 |      0.000 |  0.420 |
| leave-area-out:LH  | Spectral threshold (tuned)                | 0.801 |      0.000 |  0.357 |
| leave-area-out:LH  | DIAGNOSTIC label rule on Landsat (+slope) | 0.769 |      0.000 |  0.309 |
| leave-area-out:SO  | U-Net (paper)                             | 0.935 |      0.096 |  0.605 |
| leave-area-out:SO  | Spectral threshold (tuned)                | 0.656 |      0.070 |  0.342 |
| leave-area-out:SO  | DIAGNOSTIC label rule on Landsat (+slope) | 0.656 |      0.061 |  0.340 |
| leave-area-out:VH  | U-Net (paper)                             | 0.865 |      0.079 |  0.482 |
| leave-area-out:VH  | Spectral threshold (tuned)                | 0.920 |      0.095 |  0.496 |
| leave-area-out:VH  | DIAGNOSTIC label rule on Landsat (+slope) | 0.923 |      0.105 |  0.501 |


![U-Net split effect](figures/fig_unet_split_leakage.png)

The U-Net beats the tuned spectral threshold under the paper split (water F1 0.579 vs 0.075) and on unseen patches
(0.178 vs 0.074). It does not beat it on an unseen study area (0.049 vs 0.045). Most of the paper-split score comes from
augmented twins, and 23 labelled patches cannot support area-level generalisation claims.

### 5.2 SAR LLOW identification: all methods, ablations, oracle bounds
**T4. All SAR methods, ablations and oracle bounds (pooled over 37 patches)**

| method                                                                    |   F1 paper |   F1 strict |   precision strict |   recall strict |   mIoU paper |   mIoU strict |
|:--------------------------------------------------------------------------|-----------:|------------:|-------------------:|----------------:|-------------:|--------------:|
| R3 seeded growth: temporal-vote seeds -> KI temporal-vote zone water      |      0.251 |       0.421 |              0.336 |           0.563 |        0.559 |         0.617 |
| G0T G0 + temporal majority (+-7 d)                                        |      0.242 |       0.418 |              0.339 |           0.546 |        0.557 |         0.616 |
| R2 seeded growth: Otsu-in-mask seeds -> KI temporal-vote zone water       |      0.242 |       0.409 |              0.318 |           0.573 |        0.556 |         0.611 |
| G0 Otsu within hard mask                                                  |      0.238 |       0.403 |              0.317 |           0.553 |        0.555 |         0.609 |
| R4 seeded growth: scene-Otsu-in-mask seeds -> KI temporal-vote zone water |      0.243 |       0.387 |              0.289 |           0.586 |        0.556 |         0.600 |
| S1 scene-adaptive Otsu (whole scene) replaces the RF, AND potential mask  |      0.233 |       0.379 |              0.284 |           0.570 |        0.553 |         0.597 |
| Otsu threshold AND hard mask                                              |      0.242 |       0.352 |              0.248 |           0.606 |        0.554 |         0.583 |
| R1 seeded growth: Otsu-in-mask seeds -> Otsu zone water                   |      0.229 |       0.322 |              0.217 |           0.619 |        0.550 |         0.568 |
| H+ pooled across areas (= H)                                              |      0.604 |       0.244 |              0.172 |           0.421 |        0.704 |         0.542 |
| R4u R4 without the 4x growth cap                                          |      0.281 |       0.218 |              0.133 |           0.602 |        0.547 |         0.515 |
| G2T G2 + temporal majority (+-7 d)                                        |      0.181 |       0.152 |              0.089 |           0.525 |        0.496 |         0.479 |
| G1T G1 + temporal majority (+-7 d)                                        |      0.166 |       0.137 |              0.076 |           0.729 |        0.462 |         0.439 |
| G1 Otsu within 300 m MT zone                                              |      0.163 |       0.134 |              0.074 |           0.709 |        0.461 |         0.438 |
| H  RF on zone-relative features, threshold calibrated on training years   |      0.587 |       0.133 |              0.084 |           0.310 |        0.695 |         0.493 |
| G2 Kittler-Illingworth within 300 m MT zone                               |      0.141 |       0.117 |              0.065 |           0.575 |        0.460 |         0.438 |
| Otsu threshold (before mask)                                              |      0.070 |       0.070 |              0.037 |           0.788 |        0.297 |         0.297 |
| A0 paper: RF[HH,angle]->water AND hard mask                               |      0.126 |       0.040 |              0.146 |           0.023 |        0.523 |         0.498 |
| SAR-only RF (before mask)                                                 |      0.209 |       0.023 |              0.019 |           0.030 |        0.525 |         0.479 |
| ORACLE perfect water AND 300 m zone of MT mask                            |      0.980 |       0.948 |              1.000 |           0.902 |        0.980 |         0.950 |
| ORACLE 30 m resolution                                                    |      0.898 |       0.898 |              0.921 |           0.877 |        0.905 |         0.905 |
| ORACLE perfect water AND hard mask                                        |      0.450 |       0.831 |              1.000 |           0.711 |        0.638 |         0.852 |
| ORACLE perfect water AND multi-temporal mask                              |      0.531 |       0.689 |              1.000 |           0.525 |        0.674 |         0.758 |
| DIAGNOSTIC perfect water AND mask from BFS on S2 land cover               |      0.759 |       0.503 |              1.000 |           0.336 |        0.801 |         0.661 |
| ORACLE hard mask alone                                                    |      0.222 |       0.261 |              0.160 |           0.711 |        0.541 |         0.532 |
| DIAGNOSTIC A0 with mask from BFS on S2 land cover                         |      0.436 |       0.034 |              0.193 |           0.019 |        0.631 |         0.498 |


![SAR methods F1](figures/fig_sar_methods_f1_pos.png)

**What the ablations show (strict protocol, F1).**
* **Temporal majority vote:** small but consistent gain over a single date. G0T 0.418 vs G0 0.403; in the bootstrap,
  G0T beats the per-patch Otsu baseline by +0.066 [0.011, 0.109].
* **Seeded growth:**
  * from scene-Otsu seeds, capped (R4): 0.387 vs S1 0.379;
  * from temporal-vote seeds (R3): 0.421, the best strict F1 (+0.069 [0.019, 0.109] vs the per-patch Otsu baseline);
  * uncapped (R4u): drops to 0.218.
* **300 m zone instead of the hard mask (G1, G2):** too many false positives; precision 0.065–0.089.
* **Calibrated RF (H, H+):** 0.587 / 0.604 under the paper protocol but 0.133 / 0.244 strict. Calibrating the threshold
  on training years does not fix transfer to unseen years.

R3 and G0T score higher than S1 here, but they were not the pre-registered method. Choosing them after seeing these
results would be selection on the test set, so they are reported as ablations only.

**Oracle bounds.** With perfect water detection, LLOW F1 is capped at:
* 0.450 (paper) / 0.831 (strict) by the hard potential mask;
* 0.898 by the 30 m Landsat resolution;
* 0.980 / 0.948 by the 300 m zone.

### 5.3 Per area, and the Larsemann Hills mask experiment
**T5a. Per-area F1 (LLOW) (patches per area: CWM 9, LH 10, VH 12, SO 6)**

| protocol   | method                                                                    |   CWM |    LH |    SO |    VH |
|:-----------|:--------------------------------------------------------------------------|------:|------:|------:|------:|
| paper      | A0 paper: RF[HH,angle]->water AND hard mask                               | 0.014 | 0.121 | 0.223 | 0.113 |
| paper      | H+ pooled across areas (= H)                                              | 0.313 | 0.305 | 0.520 | 0.662 |
| paper      | ORACLE perfect water AND 300 m zone of MT mask                            | 0.861 | 0.894 | 0.975 | 0.991 |
| paper      | ORACLE perfect water AND hard mask                                        | 0.430 | 0.653 | 0.879 | 0.284 |
| paper      | Otsu threshold AND hard mask                                              | 0.037 | 0.072 | 0.492 | 0.188 |
| paper      | R4 seeded growth: scene-Otsu-in-mask seeds -> KI temporal-vote zone water | 0.031 | 0.069 | 0.494 | 0.203 |
| paper      | S1 scene-adaptive Otsu (whole scene) replaces the RF, AND potential mask  | 0.025 | 0.061 | 0.515 | 0.187 |
| strict     | A0 paper: RF[HH,angle]->water AND hard mask                               | 0.013 | 0.029 | 0.010 | 0.048 |
| strict     | H+ pooled across areas (= H)                                              | 0.078 | 0.012 | 0.151 | 0.338 |
| strict     | ORACLE perfect water AND 300 m zone of MT mask                            | 0.962 | 0.677 | 0.964 | 0.947 |
| strict     | ORACLE perfect water AND hard mask                                        | 0.256 | 0.662 | 0.513 | 0.921 |
| strict     | Otsu threshold AND hard mask                                              | 0.061 | 0.046 | 0.325 | 0.394 |
| strict     | R4 seeded growth: scene-Otsu-in-mask seeds -> KI temporal-vote zone water | 0.053 | 0.028 | 0.358 | 0.448 |
| strict     | S1 scene-adaptive Otsu (whole scene) replaces the RF, AND potential mask  | 0.052 | 0.037 | 0.306 | 0.448 |


**T5b. Per-area mIoU (patches per area: CWM 9, LH 10, VH 12, SO 6)**

| protocol   | method                                                                    |   CWM |    LH |    SO |    VH |
|:-----------|:--------------------------------------------------------------------------|------:|------:|------:|------:|
| paper      | A0 paper: RF[HH,angle]->water AND hard mask                               | 0.500 | 0.532 | 0.552 | 0.507 |
| paper      | H+ pooled across areas (= H)                                              | 0.587 | 0.589 | 0.658 | 0.725 |
| paper      | ORACLE perfect water AND 300 m zone of MT mask                            | 0.877 | 0.904 | 0.975 | 0.991 |
| paper      | ORACLE perfect water AND hard mask                                        | 0.635 | 0.742 | 0.890 | 0.563 |
| paper      | Otsu threshold AND hard mask                                              | 0.505 | 0.512 | 0.649 | 0.524 |
| paper      | R4 seeded growth: scene-Otsu-in-mask seeds -> KI temporal-vote zone water | 0.504 | 0.511 | 0.652 | 0.530 |
| paper      | S1 scene-adaptive Otsu (whole scene) replaces the RF, AND potential mask  | 0.502 | 0.508 | 0.663 | 0.526 |
| strict     | A0 paper: RF[HH,angle]->water AND hard mask                               | 0.500 | 0.507 | 0.491 | 0.486 |
| strict     | H+ pooled across areas (= H)                                              | 0.507 | 0.498 | 0.484 | 0.560 |
| strict     | ORACLE perfect water AND 300 m zone of MT mask                            | 0.963 | 0.756 | 0.964 | 0.948 |
| strict     | ORACLE perfect water AND hard mask                                        | 0.571 | 0.747 | 0.665 | 0.924 |
| strict     | Otsu threshold AND hard mask                                              | 0.512 | 0.501 | 0.585 | 0.567 |
| strict     | R4 seeded growth: scene-Otsu-in-mask seeds -> KI temporal-vote zone water | 0.510 | 0.495 | 0.597 | 0.602 |
| strict     | S1 scene-adaptive Otsu (whole scene) replaces the RF, AND potential mask  | 0.510 | 0.496 | 0.579 | 0.602 |


**T6. Larsemann Hills: before vs after the potential-LLOW mask (paper: mIoU 0.29 -> 0.74)**

| protocol   | method                                      |   f1_pos |   miou |
|:-----------|:--------------------------------------------|---------:|-------:|
| paper      | A0 paper: RF[HH,angle]->water AND hard mask |    0.121 |  0.532 |
| paper      | SAR-only RF (before mask)                   |    0.039 |  0.507 |
| strict     | A0 paper: RF[HH,angle]->water AND hard mask |    0.029 |  0.507 |
| strict     | SAR-only RF (before mask)                   |    0.057 |  0.514 |


mIoU here averages the LLOW and background classes, so ≈ 0.50 means LLOW IoU ≈ 0. The paper's per-area mIoU values
(CWM 0.82, LH 0.81, VH 0.83, SO 0.90) come from one test patch per area (paper Fig. 8). We do not reproduce the paper's
LH mIoU jump of 0.29 → 0.74 from adding the mask; ours is 0.507 → 0.532 (paper protocol).

### 5.4 Statistical comparison (patch bootstrap)
**T7. Patch bootstrap (1000 resamples): 95% CI of F1 and of the paired difference to a baseline**

| protocol   | method                                                                    | baseline                                    |    f1 |   f1_lo |   f1_hi |   diff |   diff_lo |   diff_hi |   p_le0 |
|:-----------|:--------------------------------------------------------------------------|:--------------------------------------------|------:|--------:|--------:|-------:|----------:|----------:|--------:|
| paper      | S1 scene-adaptive Otsu (whole scene) replaces the RF, AND potential mask  | A0 paper: RF[HH,angle]->water AND hard mask | 0.233 |   0.163 |   0.325 |  0.106 |     0.050 |     0.191 |   0.000 |
| paper      | H+ pooled across areas (= H)                                              | A0 paper: RF[HH,angle]->water AND hard mask | 0.604 |   0.420 |   0.733 |  0.477 |     0.297 |     0.595 |   0.000 |
| paper      | H  RF on zone-relative features, threshold calibrated on training years   | A0 paper: RF[HH,angle]->water AND hard mask | 0.587 |   0.389 |   0.725 |  0.460 |     0.276 |     0.582 |   0.000 |
| paper      | G0T G0 + temporal majority (+-7 d)                                        | A0 paper: RF[HH,angle]->water AND hard mask | 0.242 |   0.173 |   0.338 |  0.116 |     0.058 |     0.207 |   0.000 |
| paper      | R3 seeded growth: temporal-vote seeds -> KI temporal-vote zone water      | A0 paper: RF[HH,angle]->water AND hard mask | 0.251 |   0.183 |   0.339 |  0.125 |     0.064 |     0.213 |   0.000 |
| paper      | R4 seeded growth: scene-Otsu-in-mask seeds -> KI temporal-vote zone water | A0 paper: RF[HH,angle]->water AND hard mask | 0.243 |   0.173 |   0.329 |  0.117 |     0.057 |     0.199 |   0.000 |
| paper      | S1 scene-adaptive Otsu (whole scene) replaces the RF, AND potential mask  | Otsu threshold AND hard mask                | 0.233 |   0.163 |   0.325 | -0.009 |    -0.022 |     0.008 |   0.889 |
| paper      | H+ pooled across areas (= H)                                              | Otsu threshold AND hard mask                | 0.604 |   0.420 |   0.733 |  0.362 |     0.143 |     0.519 |   0.000 |
| paper      | H  RF on zone-relative features, threshold calibrated on training years   | Otsu threshold AND hard mask                | 0.587 |   0.389 |   0.725 |  0.345 |     0.127 |     0.504 |   0.000 |
| paper      | G0T G0 + temporal majority (+-7 d)                                        | Otsu threshold AND hard mask                | 0.242 |   0.173 |   0.338 |  0.000 |    -0.010 |     0.021 |   0.467 |
| paper      | R3 seeded growth: temporal-vote seeds -> KI temporal-vote zone water      | Otsu threshold AND hard mask                | 0.251 |   0.183 |   0.339 |  0.009 |    -0.008 |     0.037 |   0.177 |
| paper      | R4 seeded growth: scene-Otsu-in-mask seeds -> KI temporal-vote zone water | Otsu threshold AND hard mask                | 0.243 |   0.173 |   0.329 |  0.002 |    -0.016 |     0.024 |   0.429 |
| strict     | S1 scene-adaptive Otsu (whole scene) replaces the RF, AND potential mask  | A0 paper: RF[HH,angle]->water AND hard mask | 0.379 |   0.154 |   0.566 |  0.339 |     0.098 |     0.543 |   0.000 |
| strict     | H+ pooled across areas (= H)                                              | A0 paper: RF[HH,angle]->water AND hard mask | 0.244 |   0.134 |   0.337 |  0.204 |     0.087 |     0.305 |   0.000 |
| strict     | H  RF on zone-relative features, threshold calibrated on training years   | A0 paper: RF[HH,angle]->water AND hard mask | 0.133 |   0.067 |   0.239 |  0.093 |     0.020 |     0.210 |   0.001 |
| strict     | G0T G0 + temporal majority (+-7 d)                                        | A0 paper: RF[HH,angle]->water AND hard mask | 0.418 |   0.165 |   0.606 |  0.379 |     0.111 |     0.584 |   0.000 |
| strict     | R3 seeded growth: temporal-vote seeds -> KI temporal-vote zone water      | A0 paper: RF[HH,angle]->water AND hard mask | 0.421 |   0.176 |   0.612 |  0.381 |     0.121 |     0.589 |   0.000 |
| strict     | R4 seeded growth: scene-Otsu-in-mask seeds -> KI temporal-vote zone water | A0 paper: RF[HH,angle]->water AND hard mask | 0.387 |   0.167 |   0.576 |  0.347 |     0.111 |     0.550 |   0.000 |
| strict     | S1 scene-adaptive Otsu (whole scene) replaces the RF, AND potential mask  | Otsu threshold AND hard mask                | 0.379 |   0.154 |   0.566 |  0.027 |    -0.005 |     0.059 |   0.050 |
| strict     | H+ pooled across areas (= H)                                              | Otsu threshold AND hard mask                | 0.244 |   0.134 |   0.337 | -0.108 |    -0.267 |     0.024 |   0.897 |
| strict     | H  RF on zone-relative features, threshold calibrated on training years   | Otsu threshold AND hard mask                | 0.133 |   0.067 |   0.239 | -0.219 |    -0.418 |    -0.022 |   0.987 |
| strict     | G0T G0 + temporal majority (+-7 d)                                        | Otsu threshold AND hard mask                | 0.418 |   0.165 |   0.606 |  0.066 |     0.011 |     0.109 |   0.004 |
| strict     | R3 seeded growth: temporal-vote seeds -> KI temporal-vote zone water      | Otsu threshold AND hard mask                | 0.421 |   0.176 |   0.612 |  0.069 |     0.019 |     0.109 |   0.001 |
| strict     | R4 seeded growth: scene-Otsu-in-mask seeds -> KI temporal-vote zone water | Otsu threshold AND hard mask                | 0.387 |   0.167 |   0.576 |  0.035 |     0.002 |     0.066 |   0.013 |


### 5.5 Whole-area estimates and time series
**T8. Whole-area LLOW on labelled dates (strict protocol)**

| area   | method                                                                    |   dates |   ref_km2_median |   pred_km2_median |   F1_median |   abs_rel_err_median |
|:-------|:--------------------------------------------------------------------------|--------:|-----------------:|------------------:|------------:|---------------------:|
| CWM    | A0 paper: RF[HH,angle]->water AND hard mask                               |       5 |            0.081 |             0.012 |       0.000 |                0.843 |
| CWM    | H  RF on zone-relative features, threshold calibrated on training years   |       5 |            0.081 |             0.581 |       0.071 |               11.228 |
| CWM    | H+ pooled across areas (= H)                                              |       5 |            0.081 |             0.372 |       0.055 |                3.925 |
| CWM    | R4 seeded growth: scene-Otsu-in-mask seeds -> KI temporal-vote zone water |       5 |            0.081 |             0.035 |       0.018 |                0.813 |
| CWM    | R4u R4 without the 4x growth cap                                          |       5 |            0.081 |             0.705 |       0.007 |                8.930 |
| CWM    | S1 scene-adaptive Otsu (whole scene) replaces the RF, AND potential mask  |       5 |            0.081 |             0.036 |       0.018 |                0.816 |
| LH     | A0 paper: RF[HH,angle]->water AND hard mask                               |       4 |            0.026 |             0.009 |       0.002 |                0.657 |
| LH     | H  RF on zone-relative features, threshold calibrated on training years   |       4 |            0.026 |             0.003 |       0.000 |                0.995 |
| LH     | H+ pooled across areas (= H)                                              |       4 |            0.026 |             0.113 |       0.005 |               11.554 |
| LH     | R4 seeded growth: scene-Otsu-in-mask seeds -> KI temporal-vote zone water |       4 |            0.026 |             4.120 |       0.005 |               85.003 |
| LH     | R4u R4 without the 4x growth cap                                          |       4 |            0.026 |            12.587 |       0.002 |              576.793 |
| LH     | S1 scene-adaptive Otsu (whole scene) replaces the RF, AND potential mask  |       4 |            0.026 |             3.719 |       0.006 |               73.586 |
| SO     | A0 paper: RF[HH,angle]->water AND hard mask                               |       2 |            0.967 |             0.030 |       0.019 |                0.965 |
| SO     | H  RF on zone-relative features, threshold calibrated on training years   |       2 |            0.967 |             0.389 |       0.330 |                0.579 |
| SO     | H+ pooled across areas (= H)                                              |       2 |            0.967 |             4.862 |       0.156 |                4.254 |
| SO     | R4 seeded growth: scene-Otsu-in-mask seeds -> KI temporal-vote zone water |       2 |            0.967 |             0.600 |       0.413 |                0.402 |
| SO     | R4u R4 without the 4x growth cap                                          |       2 |            0.967 |             0.693 |       0.427 |                0.317 |
| SO     | S1 scene-adaptive Otsu (whole scene) replaces the RF, AND potential mask  |       2 |            0.967 |             0.441 |       0.384 |                0.547 |
| VH     | A0 paper: RF[HH,angle]->water AND hard mask                               |       4 |            3.006 |             2.605 |       0.071 |                0.297 |
| VH     | H  RF on zone-relative features, threshold calibrated on training years   |       4 |            3.006 |            12.012 |       0.057 |                3.826 |
| VH     | H+ pooled across areas (= H)                                              |       4 |            3.006 |            15.757 |       0.118 |                3.821 |
| VH     | R4 seeded growth: scene-Otsu-in-mask seeds -> KI temporal-vote zone water |       4 |            3.006 |            37.074 |       0.092 |               10.752 |
| VH     | R4u R4 without the 4x growth cap                                          |       4 |            3.006 |            37.410 |       0.092 |               10.767 |
| VH     | S1 scene-adaptive Otsu (whole scene) replaces the RF, AND potential mask  |       4 |            3.006 |            45.688 |       0.074 |               14.313 |

**T8b. Whole-area totals over all labelled dates**

| method                                                                    |   dates |   ref_km2_total |   pred_km2_total |   F1_median |   abs_rel_err_median |
|:--------------------------------------------------------------------------|--------:|----------------:|-----------------:|------------:|---------------------:|
| A0 paper: RF[HH,angle]->water AND hard mask                               |      15 |          17.805 |            9.744 |       0.011 |                0.677 |
| H  RF on zone-relative features, threshold calibrated on training years   |      15 |          17.805 |          332.825 |       0.055 |                1.854 |
| H+ pooled across areas (= H)                                              |      15 |          17.805 |           89.315 |       0.064 |                4.413 |
| R4 seeded growth: scene-Otsu-in-mask seeds -> KI temporal-vote zone water |      15 |          17.805 |          161.265 |       0.034 |                4.774 |
| R4u R4 without the 4x growth cap                                          |      15 |          17.805 |          202.548 |       0.011 |               11.981 |
| S1 scene-adaptive Otsu (whole scene) replaces the RF, AND potential mask  |      15 |          17.805 |          192.639 |       0.034 |                5.636 |


![Whole-area check](figures/fig_whole_area.png)

![Time series](figures/fig_timeseries.png)

The time series (Fig. 9 analogue) trains the paper's RF on all labelled patches; S1 needs no training. Against the
S2-reference points (diamonds):
* **Schirmacher Oasis:** S1 follows the reference closely (median 0.762 vs 0.855 km²). The paper method is near zero
  (0.038 km²).
* **Larsemann Hills and Vestfold Hills:** S1 is far too high (medians 5.306 and 11.080 km² vs 0.053 and 2.264 km²),
  because the U-Net/BFS potential mask itself is far larger than the lakes.
* **Paper's own LH statement:** the paper reports an LH maximum of ≈ 0.5 km²; our S2 reference in the LH box never
  exceeds 0.191 km².

### 5.6 Degree days (paper Table 1)
**T9. R² of LLOW area vs NDD, decline phase (ERA5-Land for all areas) vs paper Table 1**

| area   |   year |     S1 |   paper method |   paper Table 1 |
|:-------|-------:|-------:|---------------:|----------------:|
| CWM    |   2017 | nan    |           0.69 |            0.52 |
| CWM    |   2018 | nan    |           0.66 |            0.84 |
| CWM    |   2020 | nan    |           0.48 |            0.88 |
| CWM    |   2021 |   0.46 |           0.43 |            0.57 |
| LH     |   2017 |   0.90 |           0.72 |            0.95 |
| LH     |   2018 |   1.00 |           0.91 |            0.94 |
| LH     |   2019 |   0.83 |           0.65 |            0.75 |
| LH     |   2020 | nan    |           0.64 |            0.85 |
| LH     |   2021 |   0.40 |           0.60 |            0.59 |
| SO     |   2019 |   0.98 |           0.80 |          nan    |
| SO     |   2020 |   0.97 |           0.49 |            0.78 |
| SO     |   2021 |   0.88 |           0.78 |            0.97 |
| VH     |   2017 | nan    |           0.94 |            0.72 |
| VH     |   2018 |   0.99 |           0.21 |            0.85 |
| VH     |   2019 |   0.81 |           0.93 |            0.82 |
| VH     |   2020 | nan    |           0.95 |            0.78 |
| VH     |   2021 |   0.92 |           0.98 |            0.86 |

**T9b. LLOW area over the whole time series (km²): S1 dates for the methods, clear S2 dates for the reference**

| area   | method                                                                   |    max |   median |
|:-------|:-------------------------------------------------------------------------|-------:|---------:|
| CWM    | A0 paper: RF[HH,angle]->water AND hard mask                              |  0.188 |    0.144 |
| CWM    | S1 scene-adaptive Otsu (whole scene) replaces the RF, AND potential mask |  0.367 |    0.208 |
| CWM    | reference                                                                |  0.428 |    0.225 |
| LH     | A0 paper: RF[HH,angle]->water AND hard mask                              |  0.689 |    0.039 |
| LH     | S1 scene-adaptive Otsu (whole scene) replaces the RF, AND potential mask |  5.827 |    5.306 |
| LH     | reference                                                                |  0.191 |    0.053 |
| SO     | A0 paper: RF[HH,angle]->water AND hard mask                              |  0.267 |    0.038 |
| SO     | S1 scene-adaptive Otsu (whole scene) replaces the RF, AND potential mask |  1.321 |    0.762 |
| SO     | reference                                                                |  1.095 |    0.855 |
| VH     | A0 paper: RF[HH,angle]->water AND hard mask                              |  2.506 |    0.796 |
| VH     | S1 scene-adaptive Otsu (whole scene) replaces the RF, AND potential mask | 15.899 |   11.080 |
| VH     | reference                                                                |  7.718 |    2.264 |


Mean decline-phase R² (area vs NDD) per area:

| Area | Paper | Paper method (ours) | S1 |
|---|---|---|---|
| CWM | 0.708 | 0.564 | 0.458 |
| LH | 0.816 | 0.702 | 0.784 |
| VH | 0.806 | 0.800 | 0.906 |
| SO | 0.875 | 0.690 | 0.940 |

With the paper method, decline-phase area tracks NDD in every area, but more weakly than reported (mean R² 0.564–0.800
against the paper's 0.708–0.875). S1 gives higher R² in LH, VH and SO. Where S1 over-estimates area (LH, VH), though,
its high R² reflects the seasonal darkening of the whole mask rather than accurate lake areas. Only SO, where S1's areas
match the reference, supports the temperature relationship with a well-mapped series.

### 5.7 Other figures
| | |
|---|---|
| ![potential mask](figures/fig_potential_mask.png) | ![validation strict](figures/fig_validation_strict.png) |

![validation paper protocol](figures/fig_validation_paper.png)

![U-Net examples](figures/fig_unet_examples.png)

## 6. Limitations and next steps

* **Labels:** our labels are rule-based Sentinel-2 maps, not the authors' expert annotations. Landsat label pairs are up
  to 3 days apart.
* **Sample size:** 37 SAR patches from 2019–2021 only; a strict fold trains on two years.
* **Run-to-run variation:** GPU training of the U-Net is not bit-for-bit repeatable. An earlier run of the same U-Net
  code produced different potential masks, so absolute scores of every mask-based method vary between runs. Comparisons
  *within* this run share identical masks.
* **Main remaining weakness:** the oversized potential mask in LH and VH. It limits every SAR method's whole-area accuracy.
* **Not tested here** (no numbers claimed): tightening the mask with a minimum-persistence or size rule, and
  pre-registering a temporal-vote variant of S1 for a confirmatory run.

## 7. How to reproduce

1. Kaggle → New Notebook → upload `LLOW_UNet_RF_Antarctica_Kaggle.ipynb`. Set Accelerator = GPU and Internet = ON.
2. Keep `QUICK = False`, then use *Save Version → Save & Run All*. This run took 4.39 h; downloads took 1,285 s.
3. Outputs appear in `/kaggle/working/results`. To skip downloads on a re-run, save `/kaggle/working/work` as a dataset
   and attach it; it is detected automatically. `QUICK = True` runs a ~10-minute smoke test on one area.
4. Locally: `pip install -r code/requirements.txt`, then use `code/llow` as in the notebook. `python code/make_tables.py`
   rebuilds `results/tables.md`.

## 8. Citation

```
Jiang, A., Meng, X., Huang, Y., and Shi, G.: Using deep learning and multi-source remote sensing images to map
landlocked lakes in Antarctica, The Cryosphere, 18, 5347–5364, https://doi.org/10.5194/tc-18-5347-2024, 2024.
```
Data: Microsoft Planetary Computer (Landsat C2 L2, Sentinel-1 RTC/GRD, Sentinel-2 L2A, Copernicus DEM GLO-90);
ERA5-Land via Open-Meteo.
