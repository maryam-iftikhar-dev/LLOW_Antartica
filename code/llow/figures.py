"""Figures for the reproduction (static PNGs, light surface).

Colour roles (default validated categorical slots, fixed order):
  paper method   = slot 1 blue    #257de0
  improved       = slot 2 orange  #f47230
  other baseline = slot 3 aqua    #00b894
  reference/truth and the paper's reported value = text inks (#191919 / #666666), dashed
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import labels as Lb

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
PAPER_M = "A0 paper: RF[HH,angle]->water AND hard mask"
IMPR_M = "S1 scene-adaptive Otsu (whole scene) replaces the RF, AND potential mask"   # = R.PRIMARY

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 130, "savefig.bbox": "tight",
})


def _save(fig, res, name):
    d = os.path.join(res, "figures"); os.makedirs(d, exist_ok=True)
    p = os.path.join(d, name); fig.savefig(p); plt.close(fig); return p


def _rgb743(sr):
    x = np.stack([sr[6], sr[3], sr[2]], -1).astype(np.float32)
    x = np.nan_to_num(x / (np.nanpercentile(x, 99) + 1e-6))
    return np.clip(x, 0, 1)


LC_CMAP = np.array([[0.88, 0.94, 1.0], [0.15, 0.49, 0.88], [0.55, 0.42, 0.33], [1, 1, 1]])


def _lc_img(lc):
    out = np.ones(lc.shape + (3,))
    for k in range(3):
        out[lc == k] = LC_CMAP[k]
    return out


def _err_img(ref, pred, base=None):
    """TP dark ink, FP orange, FN blue, ignore white, background light."""
    img = np.full(ref.shape + (3,), 0.96)
    if base is not None:
        img = 0.55 + 0.45 * base
    t, p = ref == 1, pred.astype(bool)
    img[t & p] = matplotlib.colors.to_rgb(INK)
    img[~t & p & (ref != 255)] = matplotlib.colors.to_rgb(ORANGE)
    img[t & ~p] = matplotlib.colors.to_rgb(BLUE)
    return img


def fig_unet_examples(R, n=6):
    pats = R.unet_patches[:n]
    net = R.unet_models.get("paper")
    fig, ax = plt.subplots(3, len(pats), figsize=(2.6 * len(pats), 8))
    ax = np.atleast_2d(ax).reshape(3, -1)
    for j, p in enumerate(pats):
        im = p["img"][:7]
        ax[0, j].imshow(_rgb743(im)); ax[0, j].set_title(f"{p['area']} {p['ldate']}", fontsize=9)
        ax[1, j].imshow(_lc_img(p["lab"]))
        ax[2, j].imshow(_lc_img(R.predict_patch(net, p["img"])))
    for i, t in enumerate(["Landsat 7-4-3", "Reference (S2)", "U-Net (paper protocol)"]):
        ax[i, 0].set_ylabel(t)
    for a in ax.ravel():
        a.set_xticks([]); a.set_yticks([]); a.grid(False)
    fig.suptitle("U-Net land cover: ice (light), open water (blue), rock (brown); patches seen in training under the paper protocol", fontsize=10, color=INK)
    return _save(fig, R.res, "fig_unet_examples.png")


def fig_validation(R, protocol="strict"):
    """Fig. 8 analogue: one patch per area, reference vs paper vs improved."""
    keys = {}
    for k in R.sar_pred:
        if k[0] == protocol and k[1] not in keys:
            keys[k[1]] = k
    if not keys:
        return None
    fig, ax = plt.subplots(4, len(keys), figsize=(3.2 * len(keys), 12.5))
    ax = np.atleast_2d(ax).reshape(4, -1)
    for j, (a, k) in enumerate(sorted(keys.items())):
        ref = R._ref_of(k)
        S = R.c["SAR_PATCH"]
        hh = R.A[a]["s1"][k[2]]["hh_db"][k[3]:k[3] + S, k[4]:k[4] + S].astype(np.float32)
        g = np.clip((np.nan_to_num(hh, nan=-20) + 25) / 30, 0, 1)
        ax[0, j].imshow(g, cmap="gray"); ax[0, j].set_title(f"{a}  S1 {k[2]}", fontsize=9)
        ax[1, j].imshow(_err_img(ref, ref == 1, np.stack([g] * 3, -1)))
        ax[2, j].imshow(_err_img(ref, R.sar_pred[k][PAPER_M], np.stack([g] * 3, -1)))
        ax[3, j].imshow(_err_img(ref, R.sar_pred[k][IMPR_M], np.stack([g] * 3, -1)))
    for i, t in enumerate(["S1 HH (dB)", "Reference LLOW", "Paper method", f"Improved ({IMPR_M.split()[0]})"]):
        ax[i, 0].set_ylabel(t)
    for a_ in ax.ravel():
        a_.set_xticks([]); a_.set_yticks([]); a_.grid(False)
    fig.suptitle(f"LLOW on held-out patches ({protocol} protocol). Dark = correct, orange = false positive, blue = missed", fontsize=10, color=INK)
    return _save(fig, R.res, f"fig_validation_{protocol}.png")


def fig_method_bars(R, df, metric="f1_pos"):
    """Paper vs strict protocol, all methods, pooled over areas; the paper's reported value dashed."""
    from .experiment import PAPER_ACC
    d = df[(df.area == "ALL")].pivot_table(index="method", columns="protocol", values=metric)
    d = d.reindex([m for m in d.index if not m.startswith("ORACLE")] + [m for m in d.index if m.startswith("ORACLE")])
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(d) + 1.2))
    y = np.arange(len(d))
    for off, (prot, col) in zip((-0.2, 0.2), (("paper", BLUE), ("strict", ORANGE))):
        if prot in d:
            ax.barh(y + off, d[prot].fillna(0), height=0.36, color=col, label=f"{prot} protocol")
            for yy, v in zip(y + off, d[prot]):
                if np.isfinite(v):
                    ax.text(v + 0.01, yy, f"{v:.2f}", va="center", fontsize=8, color=INK2)
    ref = PAPER_ACC["llow"]["f1" if metric == "f1_pos" else "miou" if metric == "miou" else "acc"]
    ax.axvline(ref, color=INK, ls="--", lw=1.2)
    ax.text(ref, len(d) - 0.3, f" paper reports {ref:.2f}", color=INK, fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels(d.index, fontsize=8.5); ax.invert_yaxis()
    ax.set_xlim(0, 1.08); ax.set_xlabel({"f1_pos": "F1 (LLOW class)", "miou": "mIoU (2 classes)", "iou_pos": "IoU (LLOW)"}.get(metric, metric))
    ax.legend(loc="lower right"); ax.grid(axis="y", visible=False)
    ax.set_title("SAR LLOW identification, all areas pooled", color=INK, loc="left")
    return _save(fig, R.res, f"fig_sar_methods_{metric}.png")


def fig_unet_protocols(R):
    u = pd.DataFrame([r for r in R.rows if r.get("stage") == "unet"])
    if u.empty:
        return None
    u["split_group"] = u.split.str.replace(r" fold \d+|:[A-Z]+", "", regex=True)
    g = u.groupby(["split_group", "method"]).f1_pos.agg(["mean", "min", "max"]).reset_index()
    order = ["augment-then-split 80/20", "patch-split", "leave-area-out"]
    meths = ["U-Net (paper)", "Spectral threshold (tuned)", "DIAGNOSTIC label rule on Landsat (+slope)"]
    cols = [BLUE, AQUA, YELLOW]
    fig, ax = plt.subplots(figsize=(8.5, 4))
    x = np.arange(len(order))
    for i, (m, c) in enumerate(zip(meths, cols)):
        s = g[g.method == m].set_index("split_group").reindex(order)
        ax.bar(x + (i - 1) * 0.26, s["mean"].fillna(0), 0.24, color=c, label=m)
        ax.errorbar(x + (i - 1) * 0.26, s["mean"], yerr=[s["mean"] - s["min"], s["max"] - s["mean"]], fmt="none", ecolor=INK2, lw=1)
    ax.axhline(0.90, color=INK, ls="--", lw=1.2); ax.text(2.45, 0.905, "paper 0.90", fontsize=9, color=INK, ha="right")
    ax.set_xticks(x); ax.set_xticklabels(["paper: augment, then\nrandom 80/20 split", "strict: unseen\npatches (5-fold)", "strict: unseen\narea"])
    ax.set_ylabel("F1 (open water class)"); ax.set_ylim(0, 1.05); ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="x", visible=False)
    ax.set_title("Landsat land cover: effect of the evaluation split (bars: mean, whiskers: range)", color=INK, loc="left", fontsize=10)
    return _save(fig, R.res, "fig_unet_split_leakage.png")


def fig_timeseries(R):
    ts = getattr(R, "ts", None)
    if ts is None or ts.empty:
        return None
    areas = [a for a in R.c["AREAS"] if a in set(ts.area)]
    years = sorted(ts.date.dt.year.unique())
    fig, ax = plt.subplots(len(areas), len(years), figsize=(3.1 * len(years), 2.5 * len(areas)), squeeze=False, sharey="row")
    for i, a in enumerate(areas):
        for j, yr in enumerate(years):
            g = ts[(ts.area == a) & (ts.date.dt.year == yr)]
            x = ax[i, j]
            for m, col, lab in ((PAPER_M, BLUE, "paper method"), (IMPR_M, ORANGE, f"improved ({IMPR_M.split()[0]})")):
                s = g[(g.method == m) & ~g.discard]
                x.plot(s.date, s.km2, color=col, lw=2, marker="o", ms=3.5, label=lab)
            r = g[g.source == "S2 reference"]
            x.plot(r.date, r.km2, ls="none", marker="D", ms=6, mfc="white", mec=INK, mew=1.5, label="S2 reference")
            if i == 0: x.set_title(str(yr), color=INK)
            if j == 0: x.set_ylabel(f"{a}\nLLOW km²")
            x.tick_params(axis="x", labelrotation=45, labelsize=7)
            x.xaxis.set_major_locator(matplotlib.dates.MonthLocator())
            x.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b"))
    ax[0, -1].legend(fontsize=8, loc="upper right")
    fig.suptitle("LLOW area, January-April (Fig. 9 analogue). Scenes flagged by the underestimate rule removed.", color=INK, fontsize=10)
    fig.tight_layout()
    return _save(fig, R.res, "fig_timeseries.png")


def fig_whole_area(R):
    d = pd.DataFrame(R.area_rows)
    if d.empty or "ref_km2" not in d:
        return None
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.4))
    for m, col, lab in ((PAPER_M, BLUE, "paper method"), (IMPR_M, ORANGE, f"improved ({IMPR_M.split()[0]})"), ("H+ pooled across areas (= H)", AQUA, "calibrated RF (H+)")):
        s = d[d.method == m]
        ax[0].scatter(s.ref_km2, s.pred_km2_valid, s=36, color=col, edgecolor="white", linewidth=1, label=lab, zorder=3)
    lim = max(d.ref_km2.max(), d.pred_km2_valid.max()) * 1.1 + 1e-3
    ax[0].plot([1e-3, lim], [1e-3, lim], color=INK2, ls="--", lw=1)
    ax[0].set_xscale("symlog", linthresh=0.01); ax[0].set_yscale("symlog", linthresh=0.01)
    ax[0].set_xlabel("reference LLOW area (km²)"); ax[0].set_ylabel("predicted (km²)"); ax[0].legend(fontsize=8)
    ax[0].set_title("Whole-area LLOW, strict protocol", color=INK, loc="left", fontsize=10)
    g = d.groupby(["area", "method"]).apply(lambda s: np.nanmedian(np.abs(s.pred_km2_valid - s.ref_km2) / np.maximum(s.ref_km2, 1e-3))).unstack()
    meths = [m for m in (PAPER_M, IMPR_M, "H+ pooled across areas (= H)") if m in g]
    x = np.arange(len(g))
    for i, (m, col) in enumerate(zip(meths, (BLUE, ORANGE, AQUA))):
        ax[1].bar(x + (i - 1) * 0.26, g[m], 0.24, color=col)
    ax[1].set_xticks(x); ax[1].set_xticklabels(g.index); ax[1].set_ylabel("median |relative area error|")
    ax[1].grid(axis="x", visible=False)
    ax[1].set_title("Area error per study area", color=INK, loc="left", fontsize=10)
    return _save(fig, R.res, "fig_whole_area.png")


def fig_potential(R):
    areas = R.c["AREAS"]
    fig, ax = plt.subplots(1, len(areas), figsize=(4.2 * len(areas), 3.6), squeeze=False)
    for j, a in enumerate(areas):
        pot, _ = R.potential(a, "paper")
        dom = R.A[a]["s2"]["domain"]
        img = np.full(pot.shape + (3,), 0.97)
        img[dom] = LC_CMAP[2] * 0.5 + 0.5
        img[pot] = matplotlib.colors.to_rgb(BLUE)
        ax[0, j].imshow(img); ax[0, j].set_title(f"{a}: potential LLOW {pot.sum() * 1e-4:.2f} km²", fontsize=9, color=INK)
        ax[0, j].set_xticks([]); ax[0, j].set_yticks([]); ax[0, j].grid(False)
    fig.suptitle("Potential LLOW mask (blue, paper protocol) over the S2 rock domain (tan)", color=INK, fontsize=10)
    return _save(fig, R.res, "fig_potential_mask.png")


def all_figures(R, df):
    global IMPR_M
    IMPR_M = getattr(R, "PRIMARY", IMPR_M)
    out = []
    for fn, args in ((fig_unet_examples, (R,)), (fig_unet_protocols, (R,)), (fig_potential, (R,)),
                     (fig_validation, (R, "strict")), (fig_validation, (R, "paper")),
                     (fig_method_bars, (R, df, "f1_pos")), (fig_method_bars, (R, df, "miou")),
                     (fig_whole_area, (R,)), (fig_timeseries, (R,))):
        try:
            out.append(fn(*args))
        except Exception as e:
            print("figure failed:", fn.__name__, repr(e)[:200])
    return [o for o in out if o]
