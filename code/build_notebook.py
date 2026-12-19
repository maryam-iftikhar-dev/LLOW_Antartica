"""Build an unexecuted copy of the Kaggle notebook from code/llow/*.py (single source of truth)."""
import json, os

ROOT = os.path.join(os.path.dirname(__file__), "..")
MODULES = ["data", "labels", "metrics", "unet", "pipeline", "fetch", "experiment", "figures"]

cells = []
md = lambda s: cells.append(dict(cell_type="markdown", metadata={}, source=s.strip("\n")))
code = lambda s: cells.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s.strip("\n")))

md("""
# Reproducing and improving: Antarctic landlocked lake open water (LLOW) mapping

**Paper:** Jiang, A., Meng, X., Huang, Y., and Shi, G.: Using deep learning and multi-source remote sensing images to map
landlocked lakes in Antarctica, *The Cryosphere*, 18, 5347–5364, https://doi.org/10.5194/tc-18-5347-2024, 2024.

No official code or labels were released. This notebook re-implements the workflow (U-Net on Landsat 8/9 → BFS →
potential LLOW mask → random forest on Sentinel-1 HH + incidence angle) and evaluates it under the paper's protocol
**and** a strict, leakage-free protocol (held-out years and areas), with baselines, oracle ceilings and bootstrap CIs.

**Improvement (S1, pre-registered primary method).** A per-area random forest on absolute HH backscatter does not
transfer to unseen years, because open-water backscatter shifts with wind and floating ice. S1 keeps the paper's
pipeline (U-Net → BFS → potential mask) but replaces the random forest with an Otsu threshold recomputed on every
Sentinel-1 scene (whole scene), applied inside the potential-LLOW mask. It needs no training, so it cannot overfit the
few labelled years. S1 was chosen *before* this run, on small CPU tests (Sentinel-2 land cover in place of the U-Net,
two patch sets, whole-area check), by a rule fixed in advance: among methods that beat the paper method on both sets,
the best whole-area F1, with ties going to the simpler method. This run is its independent confirmation.

**Ablations of the improvement:**
* G: Otsu or Kittler–Illingworth thresholds in the 300 m zone of a multi-temporal Landsat mask, with or without a
  temporal majority vote over passes within ±7 days;
* R: seeded region growing from S1 seeds, capped at 4× the seed area (R4) or uncapped (R4u);
* H/H+: a random forest on threshold-relative features, with its decision threshold calibrated on held-out training years.

**Reference labels are ours, not the authors'.** They come from Sentinel-2 L2A (10 m) with a fixed spectral + slope rule,
because the paper's 23 Landsat and 46 SAR hand-labelled patches are unpublished. Read every number below in that light.

**Run settings:** Accelerator = GPU (T4 or P100), Internet = ON. Full mode needs roughly 6–9 h, most of it downloads.
Set `QUICK = True` for a ~10-minute smoke test (one area, tiny network). Everything is written to `/kaggle/working/results`.
To skip downloads on a re-run, save `/kaggle/working/work` as a Kaggle dataset and attach it — it is detected automatically.
""")

code("""
# ============================== CONFIG ==============================
QUICK = False            # True: one area (LH), 4 seasons, tiny U-Net, few patches -> smoke test
CONFIG = dict(
    QUICK=QUICK,
    AREAS=["CWM", "LH", "VH", "SO"],          # Clearwater Mesa, Larsemann Hills, Vestfold Hills, Schirmacher Oasis
    S1_YEARS=[2017, 2018, 2019, 2020, 2021],   # paper: Jan-Apr 2017-2021
    LANDSAT_YEARS=list(range(2014, 2023)),     # paper: potential mask from 2014-2022
    UNET_EPOCHS=60, UNET_BASE=64, INFER_UP=1024,   # INFER_UP: paper resamples 300x300 tiles to 1024x1024
    N_UNET_PATCHES=23, N_AUG=20,               # paper: 23 patches x (1+20) = 483 samples
    N_SAR_PATCHES=46, SAR_PATCH=300,           # paper: 46 patches of 300x300
    SEED=0,
)
RUN_TIMESERIES = not QUICK     # all ~340 S1 dates (Fig. 9) + degree days (Fig. 10 / Table 1)
DOWNLOAD_WORKERS = 6
if QUICK:  # the quick overrides in experiment.QUICK_OVERRIDES win; drop full-mode values from CONFIG
    CONFIG = dict(QUICK=True, SEED=0)
""")

code("""
!pip install -q pystac-client planetary-computer odc-stac rasterio pyproj scikit-image tabulate 2>&1 | grep -v -i "warning\\|already" | tail -3
""")

code("""
# ---------- automatic path detection ----------
import os, glob, shutil, sys
ON_KAGGLE = os.path.exists("/kaggle/working")
BASE = "/kaggle/working" if ON_KAGGLE else os.path.abspath(".")
RESULTS = os.path.join(BASE, "results")
WORK = os.path.join(BASE, "work")
SRC = os.path.join(BASE, "src")
os.makedirs(RESULTS, exist_ok=True); os.makedirs(WORK, exist_ok=True); os.makedirs(os.path.join(SRC, "llow"), exist_ok=True)
# a previously saved cache (any attached dataset containing <AREA>/s2lc_<year>.npz) is copied in
hits = sorted({os.path.dirname(h) for h in glob.glob("/kaggle/input/**/s2lc_*.npz", recursive=True)}) if ON_KAGGLE else []
for area_dir in hits:
    area = os.path.basename(area_dir)
    dst = os.path.join(WORK, area)
    if not os.path.exists(dst):
        shutil.copytree(area_dir, dst); print("cache found:", area_dir, "->", dst)
if not hits:
    print("no cached data found in /kaggle/input; everything will be downloaded from Microsoft Planetary Computer")
os.environ["LLOW_WORKERS"] = str(DOWNLOAD_WORKERS)
sys.path.insert(0, SRC)
print("RESULTS =", RESULTS, "| WORK =", WORK)
""")

md("## Source code\nEach cell writes one module of the `llow` package (identical to `src/llow/` in the repository).")
code("open(os.path.join(SRC, 'llow', '__init__.py'), 'w').close()")
for m in MODULES:
    src = open(os.path.join(ROOT, "code", "llow", f"{m}.py")).read()
    code(f"%%writefile {{SRC}}/llow/{m}.py\n" + src)

md("## 1. Data\nLandsat 8/9 C2 L2, Sentinel-1 RTC (HH, descending), Sentinel-2 L2A (reference labels), Copernicus DEM 90 m.")
code("""
import time, json, numpy as np, pandas as pd
import importlib, llow.experiment as E, llow.figures as FG
importlib.reload(E); importlib.reload(FG)
pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 70)
T0 = time.time()
R = E.Run(CONFIG, work=WORK, results=RESULTS)
print("device:", R.device); print({k: v for k, v in R.c.items()})
R.fetch()
print(f"data stage {time.time() - T0:.0f}s")
""")

md("## 2. Landsat land cover: U-Net under the paper protocol and two strict protocols\n"
   "Paper: 23 patches augmented ×20, *then* a random 80/20 split. Strict: split patches first (5-fold), and leave one study area out.")
code("""
R.make_unet_patches()
R.unet_experiments()
u = pd.DataFrame([r for r in R.rows if r.get('stage') == 'unet'])
print(f"share of paper-protocol validation samples with an augmented twin in training: {R.leak_frac:.0%}")
u.groupby(['protocol', 'split', 'method'])[['acc', 'f1_pos', 'f1_macro', 'miou']].mean().round(3)
""")

md("## 3. Potential LLOW mask (U-Net → BFS on every Landsat scene, pixel LLOW in ≥ 2 scenes, 20 m buffer)")
code("""
R.landsat_llow_maps()
for a in R.c['AREAS']:
    pot, _ = R.potential(a, 'paper')
    print(a, f"potential LLOW {pot.sum() * 1e-4:.3f} km2 from {len(R.llow30[a]['paper'])} Landsat scenes")
""")

md("## 4. Sentinel-1 LLOW: paper method, baselines, oracle bounds, improvement + ablation, both protocols\n"
   "*Paper protocol*: RF trained on 10 % of the pixels of all 46 patches (random 80/20 points) and scored on the same 46 patches; "
   "potential mask from all years. *Strict*: leave one year out per area; the potential mask excludes the test year and uses the U-Net that never saw the area.")
code("""
R.make_sar_patches()
df = R.sar_experiments()
cols = ['protocol', 'method', 'n_patches', 'acc', 'prec_pos', 'rec_pos', 'f1_pos', 'iou_pos', 'miou']
df[df.area == 'ALL'][cols].sort_values(['protocol', 'f1_pos'], ascending=[True, False]).round(3)
""")
code("""
# per-area view (paper reports per-area mIoU 0.82 CWM, 0.81 LH, 0.83 VH, 0.90 SO)
df[df.method.isin([FG.PAPER_M, 'Otsu threshold AND hard mask', R.PRIMARY, R.H_POOLED, 'R4 seeded growth: scene-Otsu-in-mask seeds -> KI temporal-vote zone water'])].pivot_table(index=['protocol', 'method'], columns='area', values='f1_pos').round(3)
""")
code("""
pd.DataFrame(R.area_rows).groupby(['area', 'method'])[['ref_km2', 'pred_km2_valid', 'whole_f1_pos']].mean().round(3)
""")

md("### Bootstrap 95% confidence intervals (patch resampling) and paired differences")
code("""
boot = []
cand = [R.PRIMARY, R.H_POOLED, R.H_METHOD] + [m for m in R.G_METHODS if m != R.PRIMARY]
for prot in ("paper", "strict"):
    for base in ("A0 paper: RF[HH,angle]->water AND hard mask", "Otsu threshold AND hard mask"):
        boot.append(E.bootstrap_ci(R, prot, [m for m in cand if m in {mm for v in R.sar_pred.values() for mm in v}], base))
boot = pd.concat(boot); boot.to_csv(os.path.join(RESULTS, "bootstrap_all.csv"), index=False)
boot.round(3)
""")

md("## 5. Time series (Fig. 9) and degree days (Fig. 10, Table 1)\nTemperature: ERA5-Land via the Open-Meteo archive API for all four areas "
   "(the paper used station data for LH and VH).")
code("""
dd = None
if RUN_TIMESERIES:
    ts = R.time_series()
    R.temperature()
    dd = R.degree_days()
    display(dd.groupby(['area', 'method'])[['R2_PDD_growth', 'R2_NDD_decline', 'max_km2']].mean().round(2))
    print('paper Table 1 (NDD R2):', E.PAPER_TABLE1)
""")

md("### Calibrated thresholds chosen for H / H+ on held-out training years")
code("""
pd.DataFrame([r for r in R.rows if r.get('stage') == 'calibration'])
""")

md("## 6. Figures and paper-vs-ours table")
code("""
figs = FG.all_figures(R, df)
summary = E.summary_tables(R, df, dd)
print(summary.round(3).to_markdown(index=False))
from IPython.display import Image, display
for f in figs:
    print(f); display(Image(f))
print(f"total runtime {(time.time() - T0) / 3600:.2f} h; outputs in {RESULTS}")
""")

for i, c in enumerate(cells):
    c["id"] = f"cell-{i:02d}"
nb = dict(cells=cells, metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"),
                                     language_info=dict(name="python"), kaggle=dict(accelerator="gpu", isInternetEnabled=True)),
          nbformat=4, nbformat_minor=5)
out = os.path.join(ROOT, "LLOW_UNet_RF_Antarctica_Kaggle_unexecuted.ipynb")
with open(out, "w") as f:
    json.dump(nb, f, indent=1)
print("wrote", out, len(cells), "cells")
