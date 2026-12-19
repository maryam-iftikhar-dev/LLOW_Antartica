"""Generate the Markdown tables used in README.md and the report directly from the
CSV/JSON files in results/ (written by the Kaggle run). No number is typed by hand.

Usage:  python code/make_tables.py  ->  writes results/tables.md
"""
import os
import json
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RES = os.path.join(ROOT, "results")
OUT = os.path.join(RES, "tables.md")

A0 = "A0 paper: RF[HH,angle]->water AND hard mask"
OTSU = "Otsu threshold AND hard mask"
S1 = "S1 scene-adaptive Otsu (whole scene) replaces the RF, AND potential mask"
R4 = "R4 seeded growth: scene-Otsu-in-mask seeds -> KI temporal-vote zone water"
HP = "H+ pooled across areas (= H)"
SHORT = {A0: "Paper method (RF on HH + angle, AND potential mask)",
         OTSU: "Otsu per patch AND potential mask (baseline)",
         S1: "**S1 improvement** (per-scene Otsu replaces the RF)",
         R4: "R4 (S1 + capped seeded growth)",
         HP: "H+ (calibrated RF, pooled)"}


def md(df, floatfmt=".3f"):
    return df.to_markdown(index=False, floatfmt=floatfmt)


def main():
    out = []
    sar = pd.read_csv(os.path.join(RES, "sar_llow_results.csv"))
    allm = pd.read_csv(os.path.join(RES, "all_metrics.csv"))
    boot = pd.read_csv(os.path.join(RES, "bootstrap_all.csv"))
    whole = pd.read_csv(os.path.join(RES, "whole_area_llow.csv"))
    dd = pd.read_csv(os.path.join(RES, "degree_day_r2.csv"))
    ts = pd.read_csv(os.path.join(RES, "llow_timeseries.csv"))
    inv = json.load(open(os.path.join(RES, "data_inventory.json")))

    t = pd.DataFrame([dict(area=a, landsat_scenes=v["landsat"], s1_dates=v["s1_dates"], s2_scenes=v["s2"],
                           s1_s2_pairs=len(v["pairs_s1_s2"]), landsat_s2_pairs=len(v["pairs_landsat_s2"]))
                      for a, v in inv.items()])
    out += ["## T1. Data inventory (Jan-Apr; Landsat 2014-2022, S1/S2 2017-2021)", md(t), ""]

    rows = []
    for prot in ("paper", "strict"):
        for m in (A0, OTSU, S1, R4, HP):
            r = sar[(sar.protocol == prot) & (sar.area == "ALL") & (sar.method == m)].iloc[0]
            rows.append(dict(protocol=prot, method=SHORT[m], acc=r.acc, precision=r.prec_pos, recall=r.rec_pos,
                             F1_LLOW=r.f1_pos, mIoU=r.miou, patches=int(r.n_patches)))
    out += ["## T2. Headline: SAR LLOW identification, 37 patches, all areas pooled", md(pd.DataFrame(rows)), ""]

    u = allm[allm.stage == "unet"].copy()
    u["split_group"] = u.split.str.replace(r" fold \d+|:[A-Z]+", "", regex=True)
    g = u.groupby(["protocol", "split_group", "method"])[["acc", "f1_pos", "f1_macro", "miou"]].mean().reset_index()
    g = g.rename(columns={"f1_pos": "F1_water", "f1_macro": "F1_macro", "miou": "mIoU", "split_group": "split (mean over folds/areas)"})
    out += ["## T3. Landsat land cover (U-Net and baselines)", md(g), ""]
    loao = u[u.split.str.startswith("leave-area-out")][["split", "method", "acc", "f1_pos", "miou"]].rename(columns={"f1_pos": "F1_water", "miou": "mIoU"})
    out += ["### T3b. U-Net, leave-one-area-out detail", md(loao), ""]

    p = sar[sar.area == "ALL"].pivot_table(index="method", columns="protocol", values=["f1_pos", "prec_pos", "rec_pos", "miou"])
    p.columns = [f"{a}_{b}" for a, b in p.columns]
    p = p.reset_index()[["method", "f1_pos_paper", "f1_pos_strict", "prec_pos_strict", "rec_pos_strict", "miou_paper", "miou_strict"]]
    p = p.rename(columns={"f1_pos_paper": "F1 paper", "f1_pos_strict": "F1 strict", "prec_pos_strict": "precision strict",
                          "rec_pos_strict": "recall strict", "miou_paper": "mIoU paper", "miou_strict": "mIoU strict"})
    orc = p.method.str.startswith("ORACLE") | p.method.str.startswith("DIAGNOSTIC")
    p = pd.concat([p[~orc].sort_values("F1 strict", ascending=False), p[orc].sort_values("F1 strict", ascending=False)])
    out += ["## T4. All SAR methods, ablations and oracle bounds (pooled over 37 patches)", md(p), ""]

    sel = [A0, OTSU, S1, R4, HP, "ORACLE perfect water AND hard mask", "ORACLE perfect water AND 300 m zone of MT mask"]
    pa = sar[sar.method.isin(sel) & sar.area.isin(["CWM", "LH", "VH", "SO"])]
    n = sar[(sar.method == A0) & (sar.protocol == "paper") & sar.area.isin(["CWM", "LH", "VH", "SO"])].set_index("area").n_patches
    for metric, lab, k in (("f1_pos", "F1 (LLOW)", "a"), ("miou", "mIoU", "b")):
        t = pa.pivot_table(index=["protocol", "method"], columns="area", values=metric).reset_index()
        out += [f"## T5{k}. Per-area {lab} (patches per area: " + ", ".join(f"{a} {int(n[a])}" for a in ["CWM", "LH", "VH", "SO"]) + ")", md(t), ""]

    lh = sar[(sar.area == "LH") & sar.method.isin(["SAR-only RF (before mask)", A0])][["protocol", "method", "f1_pos", "miou"]]
    out += ["## T6. Larsemann Hills: before vs after the potential-LLOW mask (paper: mIoU 0.29 -> 0.74)", md(lh), ""]

    b = boot[boot.method.isin([S1, R4, HP, "H  RF on zone-relative features, threshold calibrated on training years",
                               "R3 seeded growth: temporal-vote seeds -> KI temporal-vote zone water", "G0T G0 + temporal majority (+-7 d)"])]
    b = b[["protocol", "method", "baseline", "f1", "f1_lo", "f1_hi", "diff", "diff_lo", "diff_hi", "p_le0"]]
    out += ["## T7. Patch bootstrap (1000 resamples): 95% CI of F1 and of the paired difference to a baseline", md(b), ""]

    whole["abs_rel_err"] = (whole.pred_km2_valid - whole.ref_km2).abs() / whole.ref_km2.clip(lower=1e-3)
    w = whole.groupby(["area", "method"]).agg(dates=("s1_date", "nunique"), ref_km2_median=("ref_km2", "median"),
                                               pred_km2_median=("pred_km2_valid", "median"), F1_median=("whole_f1_pos", "median"),
                                               abs_rel_err_median=("abs_rel_err", "median")).reset_index()
    out += ["## T8. Whole-area LLOW on labelled dates (strict protocol)", md(w), ""]
    wt = whole.groupby("method").agg(dates=("s1_date", "size"), ref_km2_total=("ref_km2", "sum"), pred_km2_total=("pred_km2_valid", "sum"),
                                      F1_median=("whole_f1_pos", "median"), abs_rel_err_median=("abs_rel_err", "median")).reset_index()
    out += ["### T8b. Whole-area totals over all labelled dates", md(wt), ""]

    paper_t1 = {2017: dict(CWM=0.52, LH=0.95, VH=0.72), 2018: dict(CWM=0.84, LH=0.94, VH=0.85),
                2019: dict(CWM=0.73, LH=0.75, VH=0.82), 2020: dict(CWM=0.88, LH=0.85, VH=0.78, SO=0.78),
                2021: dict(CWM=0.57, LH=0.59, VH=0.86, SO=0.97)}
    dd["m"] = dd.method.map({A0: "paper method", S1: "S1"})
    t = dd.pivot_table(index=["area", "year"], columns="m", values="R2_NDD_decline").reset_index()
    t["paper Table 1"] = [paper_t1.get(y, {}).get(a) for a, y in zip(t.area, t.year)]
    out += ["## T9. R² of LLOW area vs NDD, decline phase (ERA5-Land for all areas) vs paper Table 1", md(t, ".2f"), ""]
    ts["date"] = pd.to_datetime(ts["date"])
    mx = ts.groupby(["area", "method"]).km2.agg(["max", "median"]).reset_index()
    out += ["### T9b. LLOW area over the whole time series (km²): S1 dates for the methods, clear S2 dates for the reference", md(mx), ""]

    c = allm[allm.stage == "calibration"][["protocol", "area", "fold", "method", "threshold"]]
    out += ["## T10. Decision thresholds chosen for H / H+ on held-out training years", md(c, ".2f"), ""]

    open(OUT, "w").write("<!-- generated by code/make_tables.py from results/; do not edit by hand -->\n\n" + "\n".join(out))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
