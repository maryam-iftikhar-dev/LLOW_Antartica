"""All experiments: data -> U-Net (paper & strict protocols) -> potential mask ->
SAR LLOW (paper & strict protocols) -> oracle bounds -> improvement + ablation.

Every number written to RESULTS comes from code in this module."""
import os
import json
import time
import random
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from . import data as D, labels as Lb, pipeline as P, metrics as M, fetch as F
from .labels import ICE, WATER, ROCK, IGNORE

DEFAULT = dict(
    AREAS=["CWM", "LH", "VH", "SO"],
    S1_YEARS=list(range(2017, 2022)),
    LANDSAT_YEARS=list(range(2014, 2023)),
    LANDSAT_MAX_CLOUD=40,          # scene-level filter at search time
    PAIR_MAX_DAYS=1,               # S1-S2 test pairs
    LS_PAIR_MAX_DAYS=3,            # Landsat-S2 label pairs (land cover stable over days; water may change)
    POT_MAX_BOX_CLOUD=0.2,         # Landsat scenes used for the potential mask: <20% cloud in the box
    MAX_SZA=75,
    # U-Net (paper Sect. 2.2/3.1)
    N_UNET_PATCHES=23, PATCH_MIN=30, PATCH_MAX=200, N_AUG=20, VAL_FRAC=0.2,
    UNET_BASE=64, UNET_EPOCHS=60, UNET_LR=1e-4, UNET_BATCH=4, TRAIN_SIZE=256,
    INFER_TILE=300, INFER_KEEP=250, INFER_UP=1024,
    # SAR (paper Sect. 2.2/3.2/3.3)
    N_SAR_PATCHES=46, SAR_PATCH=300, RF_SAMPLE=0.10, RF_TREES=500, RF_TEST_FRAC=0.2,
    POT_MIN_COUNT=2, BUFFER_M=20,
    # improvement
    WINTER_DATES=0, IMP_TREES=200, PRIOR_DIST_CAP=300,   # winter composites only served round-1 features
    MT_ICE_FRAC=0.75, MT_MIN_WATER=2,
    GROW_MAX_RATIO=4.0,        # R*: a grown component may be at most 4x its seed area (else seeds only)
    NEIGHBOUR_DAYS=7,          # temporal-minimum feature: S1 passes within +-7 days (normally t-6, t, t+6)
    IMP_MODEL="rf",            # "rf" or "hgb" (HistGradientBoosting; much faster whole-area prediction)
    WHOLE_AREA_EVAL=True,
    MAX_TRAIN_POINTS=200_000,
    ADAPTIVE=True,             # round-2 improvement: scene-adaptive thresholds in the candidate zone (G*, H)   # multi-temporal BFS: first values tried, not tuned on test data
    LANDSAT_BRANCH="unet",   # "oracle": skip the U-Net and use BFS on the S2 reference land cover (diagnostic only)
    SEED=0, QUICK=False,
)

QUICK_OVERRIDES = dict(
    AREAS=["LH"], S1_YEARS=[2017, 2018, 2020, 2021], LANDSAT_YEARS=[2017, 2018, 2020, 2021],
    N_UNET_PATCHES=6, N_AUG=3, UNET_BASE=8, UNET_EPOCHS=2, TRAIN_SIZE=96,
    INFER_UP=None, N_SAR_PATCHES=6, RF_TREES=50, IMP_TREES=50,
)


def seed_all(s):
    random.seed(s); np.random.seed(s)
    try:
        import torch
        torch.manual_seed(s)
    except ImportError:
        pass


class Run:
    def __init__(self, cfg, work, results, log=print):
        c = dict(DEFAULT)
        if cfg.get("QUICK"):
            c.update(QUICK_OVERRIDES)
        c.update({k: v for k, v in cfg.items() if k != "QUICK" or True})
        self.c, self.work, self.res, self.log = c, work, results, log
        os.makedirs(work, exist_ok=True); os.makedirs(results, exist_ok=True)
        self.rows = []  # all metric rows
        seed_all(c["SEED"])
        try:
            import torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            self.device = "cpu"

    # ------------------------------------------------------------- bookkeeping
    def record(self, **kw):
        self.rows.append(kw)
        pd.DataFrame(self.rows).to_csv(os.path.join(self.res, "all_metrics.csv"), index=False)

    def save_json(self, name, obj):
        with open(os.path.join(self.res, name), "w") as f:
            json.dump(obj, f, indent=1, default=float)

    # ------------------------------------------------------------- stage 1: data
    def fetch(self):
        c = self.c
        self.A = {}
        for a in c["AREAS"]:
            t0 = time.time()
            self.log(f"[data] {a}")
            g = D.area_grid(a)
            dem = F.fetch_dem(self.work, a)
            s2 = F.fetch_s2(self.work, a, c["S1_YEARS"], log=self.log)
            ls = F.fetch_landsat(self.work, a, c["LANDSAT_YEARS"], c["LANDSAT_MAX_CLOUD"], log=self.log)
            s2_ok = [d for d in s2["lc"] if s2["sza"][d] < c["MAX_SZA"] and (s2["lc"][d] != IGNORE).mean() > 0.3]
            s1_dates = []
            for yr in c["S1_YEARS"]:
                s1_dates += sorted({str(i.datetime.date()) for i in (F._retry(D.search_s1, a, f"{yr}-01-01", f"{yr}-04-30") or [])})
            pairs_s1 = F.paired_dates(s1_dates, s2_ok, c["PAIR_MAX_DAYS"])
            ls_in_s1yrs = [d for d in ls if int(d[:4]) in c["S1_YEARS"]
                           and ls[d]["cloud"][ls[d]["valid"]].mean() < 0.5]  # box mostly clear
            pairs_ls = F.paired_dates(ls_in_s1yrs, s2_ok, c["LS_PAIR_MAX_DAYS"])
            need = set(p[0] for p in pairs_s1)
            for s1d, _ in pairs_s1:  # neighbouring passes for the temporal-minimum feature
                t = pd.Timestamp(s1d)
                need |= {d for d in s1_dates if 0 < abs((pd.Timestamp(d) - t).days) <= c["NEIGHBOUR_DAYS"]}
            s1 = F.fetch_s1(self.work, a, sorted(need), log=self.log)
            win = F.fetch_s1_winter(self.work, a, c["S1_YEARS"], c["WINTER_DATES"], log=self.log) if c["WINTER_DATES"] else {}
            self.A[a] = dict(grid=g, dem=dem, slope=D.slope_deg(dem), s2=s2, ls=ls, s1=s1, winter=win,
                             pairs_s1=[p for p in pairs_s1 if p[0] in s1], pairs_ls=pairs_ls, s1_dates=s1_dates)
            self.log(f"[data] {a}: S2 {len(s2['lc'])} (usable {len(s2_ok)}), Landsat {len(ls)}, "
                     f"S1 dates {len(s1_dates)}, S1-S2 pairs {len(self.A[a]['pairs_s1'])}, "
                     f"L-S2 pairs {len(pairs_ls)}, winter refs {len(win)}  ({time.time() - t0:.0f}s)")
        inv = {a: dict(landsat=len(v["ls"]), s1_dates=len(v["s1_dates"]), s2=len(v["s2"]["lc"]),
                       pairs_s1_s2=v["pairs_s1"], pairs_landsat_s2=v["pairs_ls"]) for a, v in self.A.items()}
        self.save_json("data_inventory.json", inv)

    # ------------------------------------------------------------- stage 2: U-Net patches
    def label30(self, a, s2date):
        A = self.A[a]
        h, w = A["grid"].shape(30)
        return P.fit_shape(Lb.to_30m(A["s2"]["lc"][s2date]), (h, w), IGNORE)

    def make_unet_patches(self):
        c = self.c
        rng = np.random.default_rng(c["SEED"])
        areas = [a for a in c["AREAS"] if self.A[a]["pairs_ls"]]
        per = {a: c["N_UNET_PATCHES"] // len(areas) for a in areas}
        for a in areas[: c["N_UNET_PATCHES"] - sum(per.values())]:
            per[a] += 1
        patches = []
        for a in areas:
            pairs = self.A[a]["pairs_ls"]
            got, tries = 0, 0
            while got < per[a] and tries < 5000:
                tries += 1
                ld, sd = pairs[(got + tries) % len(pairs)]
                rec = self.A[a]["ls"][ld]
                lab = self.label30(a, sd).copy()
                lab[~rec["valid"] | rec["cloud"]] = IGNORE
                H, W = lab.shape
                s = int(rng.integers(c["PATCH_MIN"], min(c["PATCH_MAX"], H, W) + 1))
                y, x = int(rng.integers(0, H - s + 1)), int(rng.integers(0, W - s + 1))
                L = lab[y:y + s, x:x + s]
                if (L != IGNORE).mean() < 0.9 or (L == ROCK).mean() < 0.05:
                    continue
                if (L == WATER).sum() == 0 and tries < 4000:
                    continue  # prefer patches that contain water (paper's patches show lakes)
                if any(p["area"] == a and p["ldate"] == ld and abs(p["y"] - y) < s // 2 and abs(p["x"] - x) < s // 2 for p in patches):
                    continue
                img = P.landsat_input(rec["sr"].astype(np.float32))[:, y:y + s, x:x + s]
                sl30 = P.fit_shape(self.A[a]["slope"][1::3, 1::3], lab.shape, 0)[y:y + s, x:x + s]
                img = np.concatenate([img, sl30[None].astype(np.float32) / 90.0])  # ch 7 = slope (baselines only)
                patches.append(dict(area=a, ldate=ld, sdate=sd, y=y, x=x, s=s, img=img, lab=L))
                got += 1
        self.unet_patches = patches
        self.log(f"[unet] {len(patches)} labelled Landsat patches: " +
                 ", ".join(f"{a}:{sum(p['area'] == a for p in patches)}" for a in areas))
        return patches

    # ------------------------------------------------------------- augmentation (Sect. 3.1)
    @staticmethod
    def augment(img, lab, rng):
        from scipy.ndimage import rotate, shift
        k = rng.integers(0, 4)  # none / vertical / horizontal / both mirrors
        if k in (1, 3): img, lab = img[:, ::-1], lab[::-1]
        if k in (2, 3): img, lab = img[:, :, ::-1], lab[:, ::-1]
        s = img.shape[-1]
        dy, dx = rng.uniform(-0.1, 0.1, 2) * s
        ang = rng.uniform(0, 360)
        img = np.stack([rotate(shift(b, (dy, dx), order=0, mode="reflect"), ang, reshape=False, order=0, mode="reflect") for b in img])
        lab = rotate(shift(lab, (dy, dx), order=0, mode="reflect"), ang, reshape=False, order=0, mode="reflect")
        return np.ascontiguousarray(img), np.ascontiguousarray(lab)

    def expand(self, idx, rng, n_aug):
        out = []
        for i in idx:
            p = self.unet_patches[i]
            out.append((p["img"], p["lab"], i, False))
            for _ in range(n_aug):
                im, lb = self.augment(p["img"], p["lab"], rng)
                out.append((im, lb, i, True))
        return out

    # ------------------------------------------------------------- U-Net training
    def _resize(self, img, lab, size):
        import torch, torch.nn.functional as Fn
        t = Fn.interpolate(torch.from_numpy(img)[None], size=(size, size), mode="nearest")[0]
        l = Fn.interpolate(torch.from_numpy(lab.astype(np.float32))[None, None], size=(size, size), mode="nearest")[0, 0].long()
        return t, l

    def train_unet(self, samples, tag):
        import torch
        from .unet import ResUNet
        c = self.c
        seed_all(c["SEED"])
        net = ResUNet(7, 3, c["UNET_BASE"]).to(self.device)  # 7 OLI bands; channel 7 (slope) is not a U-Net input
        opt = torch.optim.Adam(net.parameters(), lr=c["UNET_LR"])
        X = [self._resize(im[:7], lb, c["TRAIN_SIZE"]) for im, lb, _, _ in samples]
        cnt = np.bincount(np.concatenate([l[l != IGNORE].numpy().ravel() for _, l in X]), minlength=3).astype(float)
        # loss weights unstated in the paper; square-root inverse class frequency (plain inverse
        # frequency made the rare water class dominate and collapse predictions in tests)
        w = torch.tensor(np.sqrt(cnt.sum() / (3 * np.maximum(cnt, 1))), dtype=torch.float32, device=self.device)
        lossf = torch.nn.CrossEntropyLoss(weight=w, ignore_index=IGNORE)
        scaler = torch.amp.GradScaler("cuda", enabled=self.device == "cuda")
        net.train()
        hist = []
        for ep in range(c["UNET_EPOCHS"]):
            order = np.random.permutation(len(X)); tot = 0
            for b in range(0, len(X), c["UNET_BATCH"]):
                bi = order[b:b + c["UNET_BATCH"]]
                xb = torch.stack([X[i][0] for i in bi]).to(self.device)
                yb = torch.stack([X[i][1] for i in bi]).to(self.device)
                opt.zero_grad()
                with torch.autocast(device_type="cuda", enabled=self.device == "cuda"):
                    loss = lossf(net(xb).float(), yb)
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
                tot += loss.item() * len(bi)
            hist.append(tot / len(X))
            if ep % 10 == 0 or ep == c["UNET_EPOCHS"] - 1:
                self.log(f"   [{tag}] epoch {ep + 1}/{c['UNET_EPOCHS']} loss {hist[-1]:.4f}")
        net.eval()
        return net, hist

    def predict_patch(self, net, img):
        import torch
        t, _ = self._resize(img[:7], np.zeros(img.shape[1:], np.uint8), self.c["TRAIN_SIZE"])
        with torch.no_grad():
            p = net(t[None].to(self.device)).argmax(1)[0].float()
        import torch.nn.functional as Fn
        p = Fn.interpolate(p[None, None], size=img.shape[1:], mode="nearest")[0, 0]
        return p.cpu().numpy().astype(np.uint8)

    def tune_threshold_baseline(self, samples):
        """Grid-search the Landsat spectral-threshold baseline on training samples only."""
        best = None
        for ndwi_t in (0.0, 0.1, 0.15, 0.2, 0.3):
            for nir in (0.08, 0.12, 0.16):
                for swir in (0.02, 0.03, 0.05):
                    for ndsi in (0.3, 0.4, 0.5):
                        preds = [P.threshold_landcover_landsat(np.where(im[:7] == 0, np.nan, im[:7]), ndwi_t, ndsi, nir, swir) for im, _, _, _ in samples]
                        cm = sum(M.confusion(lb, pr, 3) for (_, lb, _, _), pr in zip(samples, preds))
                        s = M.scores(cm)["miou"]
                        if best is None or s > best[0]:
                            best = (s, dict(ndwi_t=ndwi_t, ndsi_t=ndsi, nir_max=nir, swir_max=swir))
        return best[1]

    def eval_landsat(self, net, test, protocol, split, thr=None):
        labs = [lb for _, lb, _, _ in test]
        pu = [self.predict_patch(net, im) for im, _, _, _ in test]
        pooled, mean, _ = M.patch_scores(labs, pu, 3, pos=WATER)
        self.record(stage="unet", protocol=protocol, split=split, method="U-Net (paper)", **pooled)
        if thr is not None:
            pt = [P.threshold_landcover_landsat(np.where(im[:7] == 0, np.nan, im[:7]), **thr) for im, _, _, _ in test]
            pooled_t, _, _ = M.patch_scores(labs, pt, 3, pos=WATER)
            self.record(stage="unet", protocol=protocol, split=split, method="Spectral threshold (tuned)", **pooled_t)
            # diagnostic: the reference-label rule (incl. slope < 8 deg) applied to Landsat.
            # Same rule form as the labels, so NOT a fair competitor; it measures how much
            # disagreement comes from sensor/date differences alone.
            pr = []
            for im, _, _, _ in test:
                lab = P.threshold_landcover_landsat(np.where(im[:7] == 0, np.nan, im[:7]))
                lab[(lab == WATER) & (im[7] * 90 >= Lb.S2_RULE["slope_max"])] = ROCK
                pr.append(lab)
            pooled_r, _, _ = M.patch_scores(labs, pr, 3, pos=WATER)
            self.record(stage="unet", protocol=protocol, split=split, method="DIAGNOSTIC label rule on Landsat (+slope)", **pooled_r)
            return pooled, pooled_t
        return pooled, None

    def unet_experiments(self):
        c = self.c
        n = len(self.unet_patches)
        rng = np.random.default_rng(c["SEED"])
        self.unet_models = {}
        # --- paper protocol: augment all, then random 80/20 split of the samples
        allsamp = self.expand(range(n), rng, c["N_AUG"])
        perm = rng.permutation(len(allsamp)); nv = int(round(c["VAL_FRAC"] * len(allsamp)))
        val = [allsamp[i] for i in perm[:nv]]; tr = [allsamp[i] for i in perm[nv:]]
        leak = np.mean([s[2] in {t[2] for t in tr} for s in val])
        self.log(f"[unet] paper split: {len(tr)} train / {len(val)} val samples; "
                 f"{100 * leak:.0f}% of val samples have an augmented copy of the same patch in train")
        net, hist = self.train_unet(tr, "paper")
        thr = self.tune_threshold_baseline(tr)
        sp, st = self.eval_landsat(net, val, "paper", "augment-then-split 80/20", thr)
        self.unet_models["paper"] = net
        self.save_json("unet_paper_loss.json", hist)
        self.log(f"[unet] PAPER protocol  U-Net F1(water) {sp['f1_pos']:.3f} mIoU {sp['miou']:.3f} acc {sp['acc']:.3f} | "
                 f"threshold F1 {st['f1_pos']:.3f} mIoU {st['miou']:.3f}")
        self.leak_frac = float(leak)
        # --- strict: leave-one-area-out (split before augmentation)
        areas = sorted({p["area"] for p in self.unet_patches})
        for a in areas:
            te = [i for i in range(n) if self.unet_patches[i]["area"] == a]
            trn = [i for i in range(n) if self.unet_patches[i]["area"] != a]
            if not trn:
                trn = te  # single-area quick test: no held-out area possible
            trs = self.expand(trn, rng, c["N_AUG"])
            tes = self.expand(te, rng, 0)
            net_a, _ = self.train_unet(trs, f"LOAO-{a}")
            thr_a = self.tune_threshold_baseline(trs)
            s, t = self.eval_landsat(net_a, tes, "strict", f"leave-area-out:{a}", thr_a)
            self.unet_models[f"loao_{a}"] = net_a
            self.log(f"[unet] STRICT test={a}: U-Net F1 {s['f1_pos']:.3f} mIoU {s['miou']:.3f} | thr F1 {t['f1_pos']:.3f} mIoU {t['miou']:.3f}")
        # --- strict: patch-level split (same areas, unseen patches), 5 folds
        folds = np.array_split(np.random.default_rng(c["SEED"] + 1).permutation(n), min(5, n))
        for k, te in enumerate(folds):
            trn = [i for i in range(n) if i not in set(te)]
            net_k, _ = self.train_unet(self.expand(trn, rng, c["N_AUG"]), f"patchfold{k}")
            self.eval_landsat(net_k, self.expand(te, rng, 0), "strict", f"patch-split fold {k}", self.tune_threshold_baseline(self.expand(trn, rng, 0)))

    # ------------------------------------------------------------- stage 3: Landsat LLOW + potential mask
    def landsat_llow_maps(self):
        """U-Net -> BFS on every Landsat scene, with the paper model and the
        leave-area-out model of that area."""
        c = self.c
        self.llow30 = {}
        for a in c["AREAS"]:
            if c["LANDSAT_BRANCH"] == "oracle":
                orc = self._oracle_maps(a)
                self.llow30[a] = dict(paper=orc, strict=orc, oracle=orc)
                self.log(f"[landsat] {a}: ORACLE branch, {len(orc)} S2 land-cover maps")
                continue
            nets = {"paper": self.unet_models["paper"], "strict": self.unet_models.get(f"loao_{a}", self.unet_models["paper"])}
            out = {k: {} for k in nets}
            for d, rec in sorted(self.A[a]["ls"].items()):
                if rec["cloud"][rec["valid"]].mean() >= c["POT_MAX_BOX_CLOUD"]:
                    continue
                sr = rec["sr"].astype(np.float32)
                for k, net in nets.items():
                    lab, _ = P.unet_predict_scene(net, sr, self.device, c["INFER_TILE"], c["INFER_KEEP"], c["INFER_UP"])
                    lab[rec["cloud"]] = IGNORE
                    out[k][d] = (P.landsat_llow(lab, rec["cloud"]), rec["valid"] & ~rec["cloud"], lab)
            out["oracle"] = self._oracle_maps(a)  # diagnostic: same BFS on the S2 reference land cover
            self.llow30[a] = out
            self.log(f"[landsat] {a}: LLOW mapped on {len(out['paper'])} of {len(self.A[a]['ls'])} scenes (box cloud < {c['POT_MAX_BOX_CLOUD']})")

    def _oracle_maps(self, a):
        orc = {}
        for d, lc in self.A[a]["s2"]["lc"].items():
            if self.A[a]["s2"]["sza"][d] < self.c["MAX_SZA"] and (lc != IGNORE).mean() > 0.8:
                l30 = P.fit_shape(Lb.to_30m(lc), self.A[a]["grid"].shape(30), IGNORE)
                orc[d] = (Lb.bfs_landlocked(l30), l30 != IGNORE, l30)
        return orc

    def potential(self, a, model="paper", exclude_year=None):
        shp = self.A[a]["grid"].shape(10)
        items = [(d, v) for d, v in self.llow30[a][model].items() if exclude_year is None or int(d[:4]) != exclude_year]
        if not items:
            z = np.zeros(shp, bool)
            return z, np.zeros(shp, np.float32)
        pot, cnt = P.potential_mask([v[0] for _, v in items], self.c["POT_MIN_COUNT"], self.c["BUFFER_M"])
        nobs = np.sum(np.stack([v[1] for _, v in items]).astype(np.int16), 0)
        freq = cnt / np.maximum(nobs, 1)
        freq10 = np.kron(freq, np.ones((3, 3), np.float32))
        return P.fit_shape(pot, shp, False), P.fit_shape(freq10.astype(np.float32), shp, 0)

    def potential_mt(self, a, model="paper", exclude_year=None):
        """IMPROVEMENT, Landsat branch. Single-date BFS fails when transient snow
        patches connect a lake to the ice sheet on that date. Instead build one
        composite land-cover map from all scenes: ice only where ice in >=
        MT_ICE_FRAC of valid observations (persistent ice), water where water in >=
        MT_MIN_WATER scenes, rock elsewhere; then BFS once. Returns (pot10, freq10)."""
        c = self.c
        shp = self.A[a]["grid"].shape(10)
        items = [v for d, v in self.llow30[a][model].items() if exclude_year is None or int(d[:4]) != exclude_year]
        if len(items) < 2:
            return np.zeros(shp, bool), np.zeros(shp, np.float32)
        st = np.stack([v[2] for v in items])
        nval = (st != IGNORE).sum(0)
        ice = (st == ICE).sum(0) / np.maximum(nval, 1)
        wat = (st == WATER).sum(0)
        comp = np.full(st.shape[1:], ROCK, np.uint8)
        comp[ice >= c["MT_ICE_FRAC"]] = ICE
        comp[wat >= c["MT_MIN_WATER"]] = WATER
        comp[nval == 0] = IGNORE
        ll = Lb.bfs_landlocked(comp)
        pot, _ = P.potential_mask([ll, ll], 2, c["BUFFER_M"])
        freq = np.where(ll, wat / np.maximum(nval, 1), 0).astype(np.float32)
        return P.fit_shape(pot, shp, False), P.fit_shape(np.kron(freq, np.ones((3, 3), np.float32)), shp, 0)

    # ------------------------------------------------------------- stage 4: SAR patches
    def make_sar_patches(self):
        c = self.c
        rng = np.random.default_rng(c["SEED"] + 7)
        S = c["SAR_PATCH"]
        cands = []
        for a in c["AREAS"]:
            dom = self.A[a]["s2"]["domain"]
            for s1d, s2d in self.A[a]["pairs_s1"]:
                lc = self.A[a]["s2"]["lc"][s2d]
                ref = Lb.llow_reference(lc, dom, Lb.sea_mask(self.A[a]["dem"]))
                s1 = self.A[a]["s1"][s1d]
                ref[~s1["valid"]] = IGNORE
                if (ref == 1).sum() < 20:
                    continue
                cands.append((a, s1d, s2d, ref, lc))
        if not cands:
            raise RuntimeError("no S1-S2 pairs with LLOW")
        n_per = max(1, int(np.ceil(c["N_SAR_PATCHES"] / len(cands))))
        patches = []
        for a, s1d, s2d, ref, lc in cands:
            H, W = ref.shape
            ys, xs = np.nonzero(ref == 1)
            got, tries = 0, 0
            while got < n_per and tries < 200:
                tries += 1
                k = rng.integers(len(ys))
                y = int(np.clip(ys[k] - S // 2 + rng.integers(-S // 4, S // 4 + 1), 0, H - S))
                x = int(np.clip(xs[k] - S // 2 + rng.integers(-S // 4, S // 4 + 1), 0, W - S))
                R = ref[y:y + S, x:x + S]
                if (R != IGNORE).mean() < 0.9:
                    continue
                if any(p["area"] == a and p["s1d"] == s1d and abs(p["y"] - y) < S and abs(p["x"] - x) < S for p in patches):
                    continue
                patches.append(dict(area=a, s1d=s1d, s2d=s2d, y=y, x=x, year=int(s1d[:4]),
                                    gap_days=abs((pd.Timestamp(s1d) - pd.Timestamp(s2d)).days),
                                    ref=R.copy(), water=np.where(lc[y:y + S, x:x + S] == IGNORE, IGNORE, (lc[y:y + S, x:x + S] == WATER)).astype(np.uint8)))
                got += 1
        rng.shuffle(patches)
        # keep N, but at least one per area if possible
        keep, seen = [], set()
        for p in patches:
            if p["area"] not in seen:
                keep.append(p); seen.add(p["area"])
        for p in patches:
            if len(keep) >= c["N_SAR_PATCHES"]:
                break
            if p not in keep:
                keep.append(p)
        self.sar_patches = keep
        self.log(f"[sar] {len(keep)} SAR patches of {S}x{S}: " +
                 ", ".join(f"{a}:{sum(p['area'] == a for p in keep)}" for a in c["AREAS"]) +
                 f"; years {sorted({p['year'] for p in keep})}")

    def sar_feats(self, a, s1d, sl=None, prior=None, prior_mt=None):
        """Per-pixel features for one S1 date of area a, over slice sl (whole area if None).
        prior = (pot, freq) full-area arrays from the Landsat branch."""
        A = self.A[a]
        r = A["s1"].get(s1d) if s1d in A["s1"] else A["s1_all"][s1d]
        sl = sl or (slice(None), slice(None))
        hh = r["hh_db"][sl].astype(np.float32)
        ang = r["angle"][sl].astype(np.float32) if r["angle"].ndim == 2 else np.zeros_like(hh)
        med = np.nanmedian(hh) if np.isfinite(hh).any() else 0.0
        hhf = np.nan_to_num(hh, nan=med)
        win = A["winter"].get(int(s1d[:4]))
        dwin = hhf - np.nan_to_num(win[sl].astype(np.float32), nan=med) if win is not None else np.zeros_like(hhf)
        m5 = ndi.uniform_filter(hhf, 5)
        s5 = np.sqrt(np.maximum(ndi.uniform_filter(hhf ** 2, 5) - m5 ** 2, 0))
        st = self._scene_stats(a, s1d)
        f = dict(hh=hhf, angle=ang, dwin=dwin, dwin_m5=ndi.uniform_filter(dwin, 5), hh_m5=m5, hh_s5=s5,
                 slope=A["slope"][sl], valid=r["valid"][sl],
                 # scene-relative versions (IMPROVEMENT): remove date-to-date backscatter shifts
                 hh_rel=hhf - st["hh_med"], otsu_m=hhf - st["otsu"], dwin_rel=dwin - st["dwin_med"],
                 hh_rel_m5=m5 - st["hh_med"])
        # temporal minimum over neighbouring passes (wind roughening / speckle are transient)
        stack = [hhf]
        t = pd.Timestamp(s1d)
        pool = A["s1_all"] if "s1_all" in A else A["s1"]
        for d, rr in pool.items():
            if d != s1d and 0 < abs((pd.Timestamp(d) - t).days) <= self.c["NEIGHBOUR_DAYS"]:
                v = rr["hh_db"][sl].astype(np.float32)
                stack.append(np.where(np.isfinite(v), v, hhf))
        hmin = ndi.uniform_filter(np.min(stack, 0), 3)
        f["hh_min"] = hmin
        f["hh_min_rel"] = hmin - st["hh_med"]
        f["n_nb"] = np.full(hhf.shape, len(stack) - 1, np.float32)
        if prior is not None:
            pot, freq = prior
            f["prior_freq"] = ndi.gaussian_filter(freq[sl], 1.5)
            dist = ndi.distance_transform_edt(~pot[sl]) * 10.0 if pot[sl].any() else np.full(hh.shape, 1e4)
            f["prior_dist"] = np.minimum(dist, self.c["PRIOR_DIST_CAP"])
            f["cand"] = dist < self.c["PRIOR_DIST_CAP"]   # candidate zone of the soft-prior variants
            f["pot"] = pot[sl]
        if prior_mt is not None:
            pot, freq = prior_mt
            f["mt_freq"] = ndi.gaussian_filter(freq[sl], 1.5)
            dist = ndi.distance_transform_edt(~pot[sl]) * 10.0 if pot[sl].any() else np.full(f["hh"].shape, 1e4)
            f["mt_dist"] = np.minimum(dist, self.c["PRIOR_DIST_CAP"])
            f["mt_cand"] = dist < self.c["PRIOR_DIST_CAP"]
            f["mt_pot"] = pot[sl]
        return f

    def _scene_stats(self, a, s1d):
        """Whole-scene median HH, Otsu threshold and median winter change, cached."""
        cache = self.__dict__.setdefault("_sstats", {})
        if (a, s1d) not in cache:
            A = self.A[a]
            r = A["s1"].get(s1d) if s1d in A["s1"] else A["s1_all"][s1d]
            hh = r["hh_db"].astype(np.float32)
            ok = r["valid"] & np.isfinite(hh)
            v = hh[ok]
            win = A["winter"].get(int(s1d[:4]))
            dw = (hh - win.astype(np.float32))[ok & np.isfinite(win)] if win is not None else np.zeros(1)
            cache[(a, s1d)] = dict(hh_med=float(np.median(v)) if v.size else 0.0,
                                   otsu=float(P.otsu_water(hh, ok)[1]) if v.size > 100 else 0.0,
                                   dwin_med=float(np.median(dw)) if dw.size else 0.0)
        return cache[(a, s1d)]

    def patch_feats(self, p, prior, prior_mt=None):
        S = self.c["SAR_PATCH"]
        return self.sar_feats(p["area"], p["s1d"], (slice(p["y"], p["y"] + S), slice(p["x"], p["x"] + S)), prior, prior_mt)

    # ------------------------------------------------------------- RF helpers
    def _rf(self, n_trees, seed):
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=n_trees, n_jobs=-1, random_state=seed, min_samples_leaf=2)

    def _stack(self, feats, names, idx=None):
        X = np.stack([feats[n].ravel() for n in names], 1).astype(np.float32)
        return X if idx is None else X[idx]

    # The paper's SAR model. (Round-1 learned variants were removed from the final repository.)
    VARIANTS = {  # name: (features, training target, hard-mask key or None, candidate-zone key or None)
        "A0 paper: RF[HH,angle]->water AND hard mask": (["hh", "angle"], "water", "pot", None),
    }
    POOLED = {}
    WHOLE_AREA = ("A0 paper: RF[HH,angle]->water AND hard mask",)

    def _spec(self, vname):
        return self.VARIANTS[self.POOLED.get(vname, vname)]

    def fit_variant(self, vname, trn, Ftr, rng, paper_split=False):
        names, target, _, _ = self._spec(vname)
        c = self.c
        X, y = [], []
        for p, f in zip(trn, Ftr):
            lab = (p["water"] if target == "water" else p["ref"]).ravel()
            ok = np.nonzero(lab != IGNORE)[0]
            sel = rng.choice(ok, max(1, int(c["RF_SAMPLE"] * len(ok))), replace=False)
            X.append(self._stack(f, names, sel)); y.append(lab[sel])
        X = np.concatenate(X); y = np.concatenate(y)
        if len(y) > c["MAX_TRAIN_POINTS"]:  # compute cap (keeps class balance on average)
            keep = rng.choice(len(y), c["MAX_TRAIN_POINTS"], replace=False); X, y = X[keep], y[keep]
        trees = c["RF_TREES"] if vname.startswith("A0") else c["IMP_TREES"]
        if c["IMP_MODEL"] == "hgb" and target == "ref":  # improvement models only; paper RF untouched
            from sklearn.ensemble import HistGradientBoostingClassifier
            m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=c["SEED"]).fit(X, y)
            return m, np.nan
        if paper_split:  # paper: random 80/20 split of the sampled points
            perm = rng.permutation(len(y)); nt = int(c["RF_TEST_FRAC"] * len(y))
            rf = self._rf(trees, c["SEED"]).fit(X[perm[nt:]], y[perm[nt:]])
            return rf, float((rf.predict(X[perm[:nt]]) == y[perm[:nt]]).mean())
        return self._rf(trees, c["SEED"]).fit(X, y), np.nan

    def apply_variant(self, vname, rf, f, chunk=2_000_000):
        names, _, hard, soft = self._spec(vname)
        shp = f["hh"].shape
        todo = np.ones(shp, bool)
        if hard:
            todo &= f[hard]
        if soft:
            todo &= f[soft]
        todo &= f["valid"]
        out = np.zeros(shp, np.uint8)
        raw = None
        idx = np.flatnonzero(todo)
        if 1 in rf.classes_ and len(idx):
            k = list(rf.classes_).index(1)
            X = self._stack(f, names)
            pr = np.concatenate([rf.predict_proba(X[idx[b:b + chunk]])[:, k] for b in range(0, len(idx), chunk)])
            out.ravel()[idx] = pr > 0.5
        return out

    # ------------------------------------------------------------- IMPROVEMENT round 2: scene-adaptive thresholds
    # Diagnosis: a per-area RF on absolute backscatter does not transfer to unseen years (open-water
    # backscatter shifts with wind / floating ice), whereas a threshold recomputed on every scene does. G* methods are training-free; H is trained but its
    # decision threshold is calibrated on held-out TRAINING years only.
    G_METHODS = {
        "G0 Otsu within hard mask": ("w_hard", "pot"),
        "G1 Otsu within 300 m MT zone": ("w_zo", "mt_cand"),
        "G2 Kittler-Illingworth within 300 m MT zone": ("w_ki", "mt_cand"),
        "G1T G1 + temporal majority (+-7 d)": ("tv_zo", "mt_cand"),
        "G2T G2 + temporal majority (+-7 d)": ("tv_ki", "mt_cand"),
        "G0T G0 + temporal majority (+-7 d)": ("tv_hard", "pot"),
        "R1 seeded growth: Otsu-in-mask seeds -> Otsu zone water": ("grow_zo", "mt_cand"),
        "R2 seeded growth: Otsu-in-mask seeds -> KI temporal-vote zone water": ("grow_ki_tv", "mt_cand"),
        "R3 seeded growth: temporal-vote seeds -> KI temporal-vote zone water": ("grow_tv", "mt_cand"),
        "R4 seeded growth: scene-Otsu-in-mask seeds -> KI temporal-vote zone water": ("grow_glob", "mt_cand"),
        "R4u R4 without the 4x growth cap": ("grow_glob_nocap", "mt_cand"),
        "S1 scene-adaptive Otsu (whole scene) replaces the RF, AND potential mask": ("w_glob", "pot"),
    }
    H_METHOD = "H  RF on zone-relative features, threshold calibrated on training years"
    H_POOLED = "H+ pooled across areas (= H)"
    H_FEATS = ["zone_m", "zone_m5", "ki_m", "tvote_ki", "tvote_zo", "tvote_hard", "grow_any", "angle", "hh_s5", "mt_freq", "mt_dist"]
    # slope is deliberately NOT used by H: the reference-label rule contains slope < 8 deg
    # Pre-registered primary method of round 2, fixed BEFORE the 2nd Kaggle run on the basis of small CPU
    # tests (S2 land cover in place of the U-Net; patch sets of 37 and 41 patches, whole-area check).
    # Selection rule (fixed before the last local round): among methods that beat the paper method on
    # both local patch sets, take the best whole-area F1; ties -> the simpler method. Result: S1 (ties R4).
    PRIMARY = "S1 scene-adaptive Otsu (whole scene) replaces the RF, AND potential mask"

    def _sl(self, p):
        S = self.c["SAR_PATCH"]
        return (slice(p["y"], p["y"] + S), slice(p["x"], p["x"] + S))

    def _s1rec(self, a, d):
        A = self.A[a]
        return A["s1"][d] if d in A["s1"] else A["s1_all"][d]

    def _neighbours(self, a, s1d):
        A = self.A[a]
        dates = set(A["s1"]) | set(A.get("s1_all", {}))
        t = pd.Timestamp(s1d)
        return sorted(d for d in dates if d != s1d and abs((pd.Timestamp(d) - t).days) <= self.c["NEIGHBOUR_DAYS"])

    def _region(self, a, prior, prior_mt, key):
        mpot = prior_mt[0]
        zone = (ndi.distance_transform_edt(~mpot) * 10.0 < self.c["PRIOR_DIST_CAP"]) if mpot.any() else np.zeros(mpot.shape, bool)
        zone &= ~Lb.sea_mask(self.A[a]["dem"])   # the ocean (DEM = 0 m) is never landlocked
        return dict(key=key, hard=prior[0], zone=zone)

    def _thr(self, a, d, R, which, kind):
        cache = self.__dict__.setdefault("_thr_cache", {})
        k = (a, d, R["key"], which, kind)
        if k not in cache:
            r = self._s1rec(a, d)
            hh = r["hh_db"].astype(np.float32)
            ok = r["valid"] & np.isfinite(hh) & R[which]
            v = hh[ok]
            cache[k] = (P.otsu_threshold(v) if kind == "otsu" else P.ki_threshold(v)) if v.size >= 200 else np.nan
        return cache[k]

    def _water_full(self, a, d, R):
        """Whole-area single-date water maps for date d (cached): Otsu in hard mask, Otsu / KI in zone."""
        cache = self.__dict__.setdefault("_wfull", {})
        k = (a, d, R["key"])
        if k not in cache:
            r = self._s1rec(a, d)
            hh = r["hh_db"].astype(np.float32)
            nz = lambda t: t if np.isfinite(t) else -np.inf
            with np.errstate(invalid="ignore"):
                cache[k] = dict(valid=r["valid"] & np.isfinite(hh),
                                w_hard=hh < nz(self._thr(a, d, R, "hard", "otsu")),
                                w_zo=hh < nz(self._thr(a, d, R, "zone", "otsu")),
                                w_ki=hh < nz(self._thr(a, d, R, "zone", "ki")))
            if len(cache) > 12:  # bound memory (whole-area arrays)
                cache.pop(next(iter(cache)))
        return cache[k]

    def _adaptive_full(self, a, s1d, R):
        """Whole-area adaptive maps for one date (cached): single-date maps, temporal votes over
        passes within +-NEIGHBOUR_DAYS, and seeded region growing (connected components of zone
        water that touch confident water inside the hard mask)."""
        cache = self.__dict__.setdefault("_afull", {})
        k = (a, s1d, R["key"])
        if k in cache:
            return cache[k]
        cur = self._water_full(a, s1d, R)
        votes = {n: [cur[n].astype(np.float32)] for n in ("w_hard", "w_zo", "w_ki")}
        for d in self._neighbours(a, s1d):
            w = self._water_full(a, d, R)
            for n in votes:
                votes[n].append(np.where(w["valid"], w[n], cur[n]).astype(np.float32))
        out = dict(cur)
        for n, short in (("w_hard", "hard"), ("w_zo", "zo"), ("w_ki", "ki")):
            out[f"tvote_{short}"] = np.mean(votes[n], 0).astype(np.float16)
            out[f"tv_{short}"] = out[f"tvote_{short}"] >= 0.5          # ties count as water
        st = np.ones((3, 3), bool)

        def grow(cand, seed, cap=None):
            """Connected zone-water components that contain a seed (seed = water inside the hard mask).
            A component larger than GROW_MAX_RATIO x its seed pixels is rejected (wet-snow fields,
            the paper's own failure case), leaving only its seeds."""
            sd = seed & R["hard"]
            lab, nlab = ndi.label((cand & R["zone"]) | sd, structure=st)
            if nlab == 0:
                return np.zeros(cand.shape, bool)
            size = np.bincount(lab.ravel(), minlength=nlab + 1)
            nseed = np.bincount(lab.ravel(), weights=sd.ravel(), minlength=nlab + 1)
            cap = self.c["GROW_MAX_RATIO"] if cap is None else cap
            keep = (nseed > 0) & (size <= cap * np.maximum(nseed, 1))
            keep[0] = False
            return keep[lab] | sd

        # whole-scene Otsu (the strongest round-1 baseline) as seeds
        t_g = self._scene_stats(a, s1d)["otsu"]
        hh = self._s1rec(a, s1d)["hh_db"].astype(np.float32)
        with np.errstate(invalid="ignore"):
            out["w_glob"] = hh < t_g
        out["grow_glob"] = grow(out["tv_ki"], out["w_glob"])
        out["grow_glob_nocap"] = grow(out["tv_ki"], out["w_glob"], cap=np.inf)
        out["grow_zo"] = grow(cur["w_zo"], cur["w_hard"])
        out["grow_ki_tv"] = grow(out["tv_ki"], cur["w_hard"])
        out["grow_tv"] = grow(out["tv_ki"], out["tv_hard"])
        cache[k] = out
        if len(cache) > 3:
            cache.pop(next(iter(cache)))
        return out

    def _adaptive_feats(self, a, s1d, sl, f, R):
        """Adds the (sliced) whole-area adaptive maps and threshold-relative features to f."""
        W = self._adaptive_full(a, s1d, R)
        for n in ("w_hard", "w_zo", "w_ki", "tv_hard", "tv_zo", "tv_ki", "grow_zo", "grow_ki_tv", "grow_tv", "w_glob", "grow_glob", "grow_glob_nocap"):
            f[n] = W[n][sl]
        for n in ("tvote_hard", "tvote_zo", "tvote_ki"):
            f[n] = W[n][sl]
        t_o, t_k = self._thr(a, s1d, R, "zone", "otsu"), self._thr(a, s1d, R, "zone", "ki")
        f["zone_m"] = f["hh"] - (t_o if np.isfinite(t_o) else 0.0)
        f["zone_m5"] = f["hh_m5"] - (t_o if np.isfinite(t_o) else 0.0)
        f["ki_m"] = f["hh"] - (t_k if np.isfinite(t_k) else 0.0)
        f["grow_any"] = f["grow_ki_tv"].astype(np.float32)
        return f

    def apply_g(self, m, f):
        w, z = self.G_METHODS[m]
        return (f[w] & f[z] & f["valid"]).astype(np.uint8)

    def fit_calibrated(self, trn, Ftr, rng):
        """RF (balanced classes) on zone pixels; decision threshold = F1-optimal threshold
        of out-of-fold probabilities, folds = training years (or dates if only one year)."""
        from sklearn.ensemble import RandomForestClassifier
        c, names = self.c, self.H_FEATS

        def sample(idx):
            X, y = [], []
            for i in idx:
                p, f = trn[i], Ftr[i]
                lab = p["ref"].ravel()
                ok = np.flatnonzero((lab != IGNORE) & f["mt_cand"].ravel() & f["valid"].ravel())
                if len(ok) == 0:
                    continue
                sel = rng.choice(ok, max(1, int(c["RF_SAMPLE"] * len(ok))), replace=False)
                X.append(self._stack(f, names, sel)); y.append(lab[sel])
            if not X:
                return None, None
            X, y = np.concatenate(X), np.concatenate(y)
            if len(y) > c["MAX_TRAIN_POINTS"]:
                k = rng.choice(len(y), c["MAX_TRAIN_POINTS"], replace=False); X, y = X[k], y[k]
            return X, y

        def fit(idx):
            X, y = sample(idx)
            if X is None or len(np.unique(y)) < 2:
                return None
            return RandomForestClassifier(n_estimators=c["IMP_TREES"], min_samples_leaf=2, class_weight="balanced_subsample",
                                          n_jobs=-1, random_state=c["SEED"]).fit(X, y)

        def prob(rf, f):
            if rf is None:
                return np.zeros(f["hh"].size, np.float32)
            return rf.predict_proba(self._stack(f, names))[:, list(rf.classes_).index(1)]

        groups = [p["year"] for p in trn]
        if len(set(groups)) < 2:
            groups = [p["s1d"] for p in trn]
        P_, Y_ = [], []
        for g in sorted(set(groups)):
            tr = [i for i, gg in enumerate(groups) if gg != g]; te = [i for i, gg in enumerate(groups) if gg == g]
            if not tr:
                continue
            rf = fit(tr)
            for i in te:
                f, lab = Ftr[i], trn[i]["ref"].ravel()
                m = (lab != IGNORE) & f["mt_cand"].ravel() & f["valid"].ravel()
                P_.append(prob(rf, f)[m]); Y_.append(lab[m])
        thr = 0.5
        if P_:
            P_, Y_ = np.concatenate(P_), np.concatenate(Y_)
            best = -1
            for t in np.arange(0.05, 0.96, 0.05):
                pr = P_ >= t
                tp = (pr & (Y_ == 1)).sum(); f1 = 2 * tp / max(pr.sum() + (Y_ == 1).sum(), 1)
                if f1 > best:
                    best, thr = f1, float(t)
        return fit(list(range(len(trn)))), thr

    def apply_calibrated(self, rf, thr, f):
        out = np.zeros(f["hh"].shape, np.uint8)
        if rf is None or 1 not in rf.classes_:
            return out
        todo = np.flatnonzero((f["mt_cand"] & f["valid"]).ravel())
        if len(todo):
            X = self._stack(f, self.H_FEATS)[todo]
            out.ravel()[todo] = rf.predict_proba(X)[:, list(rf.classes_).index(1)] >= thr
        return out

    def _adaptive_fold(self, protocol, a, trn, tst, Ftr, Fte, prior, prior_mt, key, out_pred, rng):
        R = self._region(a, prior, prior_mt, key)
        for p, f in zip(trn, Ftr):
            self._adaptive_feats(a, p["s1d"], self._sl(p), f, R)
        if Fte is not Ftr:
            for p, f in zip(tst, Fte):
                self._adaptive_feats(a, p["s1d"], self._sl(p), f, R)
        for p, f in zip(tst, Fte):
            d = out_pred.setdefault((protocol, a, p["s1d"], p["y"], p["x"]), {})
            for m in self.G_METHODS:
                d[m] = self.apply_g(m, f)
        rf, thr = self.fit_calibrated(trn, Ftr, rng)
        self.record(stage="calibration", protocol=protocol, area=a, fold=str(key[2]), method=self.H_METHOD, threshold=thr)
        for p, f in zip(tst, Fte):
            out_pred[(protocol, a, p["s1d"], p["y"], p["x"])][self.H_METHOD] = self.apply_calibrated(rf, thr, f)
        if protocol == "strict" and self.c["WHOLE_AREA_EVAL"]:
            for s1d in sorted({p["s1d"] for p in tst}):
                for m in (self.PRIMARY, "R4 seeded growth: scene-Otsu-in-mask seeds -> KI temporal-vote zone water", "R4u R4 without the 4x growth cap"):
                    self._whole_area_adaptive(a, s1d, m, R, prior, prior_mt, protocol)
                self._whole_area_adaptive(a, s1d, self.H_METHOD, R, prior, prior_mt, protocol, rf, thr)

    def _whole_area_adaptive(self, a, s1d, m, R, prior, prior_mt, protocol, rf=None, thr=None):
        A = self.A[a]
        f = self.sar_feats(a, s1d, prior=prior, prior_mt=prior_mt)
        self._adaptive_feats(a, s1d, (slice(None), slice(None)), f, R)
        pred = self.apply_g(m, f) if m in self.G_METHODS else self.apply_calibrated(rf, thr, f)
        row = dict(protocol=protocol, area=a, s1_date=s1d, method=m, pred_km2=pred.sum() * 1e-4)
        s2d = dict(A["pairs_s1"]).get(s1d)
        if s2d:
            ref = Lb.llow_reference(A["s2"]["lc"][s2d], A["s2"]["domain"], Lb.sea_mask(A["dem"]))
            ref[~A["s1"][s1d]["valid"]] = IGNORE
            ok = ref != IGNORE
            row.update(s2_date=s2d, ref_km2=(ref == 1).sum() * 1e-4, valid_frac=float(ok.mean()),
                       pred_km2_valid=(pred.astype(bool) & ok).sum() * 1e-4,
                       **{f"whole_{k}": v for k, v in M.scores(M.confusion(ref, pred, 2)).items() if k in ("f1_pos", "iou_pos", "miou", "acc")})
        self.area_rows.append(row)

    def sar_experiments(self):
        """Paper protocol and strict protocol for the SAR LLOW model, the
        comparison methods, oracle bounds, the improvement ablation, and the
        whole-area LLOW area check on every labelled date."""
        c = self.c
        rng = np.random.default_rng(c["SEED"] + 11)
        out_pred, self.area_rows = {}, []
        for protocol in ("paper", "strict"):
            for a in c["AREAS"]:
                pats = [p for p in self.sar_patches if p["area"] == a]
                if not pats:
                    continue
                years = sorted({p["year"] for p in pats})
                if protocol == "paper":
                    folds = [(pats, pats, None)]  # RF points from all patches; evaluated on all patches
                elif len(years) >= 2:
                    folds = [([p for p in pats if p["year"] != y], [p for p in pats if p["year"] == y], y) for y in years]
                else:
                    self.log(f"[sar] strict {a}: patches from one year only -> leave-one-date-out")
                    ds = sorted({p["s1d"] for p in pats})
                    folds = [([p for p in pats if p["s1d"] != d], [p for p in pats if p["s1d"] == d], int(d[:4])) for d in ds] if len(ds) > 1 else []
                for trn, tst, ty in folds:
                    if not trn:
                        continue
                    model = "paper" if protocol == "paper" else "strict"
                    ex = ty if protocol == "strict" else None
                    prior = self.potential(a, model, exclude_year=ex)
                    prior_mt = self.potential_mt(a, model, exclude_year=ex)
                    Ftr = [self.patch_feats(p, prior, prior_mt) for p in trn]
                    Fte = Ftr if protocol == "paper" else [self.patch_feats(p, prior, prior_mt) for p in tst]
                    pot_o, _ = self.potential(a, "oracle", exclude_year=ty if protocol == "strict" else None)
                    S = c["SAR_PATCH"]
                    for p, f in zip(tst, Fte):
                        f["pot_orc"] = pot_o[p["y"]:p["y"] + S, p["x"]:p["x"] + S]
                    if c["ADAPTIVE"]:
                        self._adaptive_fold(protocol, a, trn, tst, Ftr, Fte, prior, prior_mt, (protocol, a, ex), out_pred, rng)
                    for vname in self.VARIANTS:
                        rf, pt_acc = self.fit_variant(vname, trn, Ftr, rng, paper_split=protocol == "paper")
                        if protocol == "paper":
                            self.record(stage="rf_points", protocol=protocol, area=a, method=vname, point_acc=pt_acc)
                        for p, f in zip(tst, Fte):
                            key = (protocol, a, p["s1d"], p["y"], p["x"])
                            d = out_pred.setdefault(key, {})
                            d[vname] = self.apply_variant(vname, rf, f)
                            if vname.startswith("A0"):
                                names = self.VARIANTS[vname][0]
                                raw = rf.predict_proba(self._stack(f, names))[:, list(rf.classes_).index(1)].reshape(f["hh"].shape) > 0.5 if 1 in rf.classes_ else np.zeros(f["hh"].shape, bool)
                                d["SAR-only RF (before mask)"] = raw.astype(np.uint8)
                                ot, _ = P.otsu_water(f["hh"])
                                d["Otsu threshold (before mask)"] = ot.astype(np.uint8)
                                d["Otsu threshold AND hard mask"] = (ot & f["pot"]).astype(np.uint8)
                                d["ORACLE perfect water AND hard mask"] = ((p["ref"] == 1) & f["pot"]).astype(np.uint8)
                                d["ORACLE hard mask alone"] = f["pot"].astype(np.uint8)
                                d["DIAGNOSTIC A0 with mask from BFS on S2 land cover"] = (raw & f["pot_orc"]).astype(np.uint8)
                                d["DIAGNOSTIC perfect water AND mask from BFS on S2 land cover"] = ((p["ref"] == 1) & f["pot_orc"]).astype(np.uint8)
                                d["ORACLE perfect water AND multi-temporal mask"] = ((p["ref"] == 1) & f["mt_pot"]).astype(np.uint8)
                                d["ORACLE perfect water AND 300 m zone of MT mask"] = ((p["ref"] == 1) & f["mt_cand"]).astype(np.uint8)
                                r30 = Lb.to_30m(np.where(p["ref"] == IGNORE, IGNORE, p["ref"] * WATER).astype(np.uint8))
                                S = p["ref"].shape
                                d["ORACLE 30 m resolution"] = P.fit_shape(np.kron(r30 == WATER, np.ones((3, 3), bool)), S, False).astype(np.uint8)
                        # whole-area LLOW on this fold's labelled dates (strict: never seen in training)
                        if protocol == "strict" and vname in self.WHOLE_AREA and c["WHOLE_AREA_EVAL"]:
                            for s1d in sorted({p["s1d"] for p in tst}):
                                self._whole_area(a, s1d, vname, rf, prior, protocol, prior_mt)
        # ---- pooled models: one RF for all areas (paper: all patches; strict: leave one year out)
        for protocol in ("paper", "strict"):
            years = sorted({p["year"] for p in self.sar_patches})
            folds = [(self.sar_patches, self.sar_patches, None)] if protocol == "paper" else \
                    [([p for p in self.sar_patches if p["year"] != y], [p for p in self.sar_patches if p["year"] == y], y) for y in years]
            for trn, tst, ty in folds:
                if not trn or not tst:
                    continue
                model = "paper" if protocol == "paper" else "strict"
                pri = {a: (self.potential(a, model, ty), self.potential_mt(a, model, ty)) for a in {p["area"] for p in trn + tst}}
                Ftr = [self.patch_feats(p, *pri[p["area"]]) for p in trn]
                Fte = Ftr if protocol == "paper" else [self.patch_feats(p, *pri[p["area"]]) for p in tst]
                if c["ADAPTIVE"]:
                    R = {a: self._region(a, *pri[a], ("pooled", protocol, ty)) for a in pri}
                    for p, f in zip(trn, Ftr):
                        self._adaptive_feats(p["area"], p["s1d"], self._sl(p), f, R[p["area"]])
                    if protocol != "paper":
                        for p, f in zip(tst, Fte):
                            self._adaptive_feats(p["area"], p["s1d"], self._sl(p), f, R[p["area"]])
                    rf, thr = self.fit_calibrated(trn, Ftr, rng)
                    for p, f in zip(tst, Fte):
                        out_pred.setdefault((protocol, p["area"], p["s1d"], p["y"], p["x"]), {})[self.H_POOLED] = self.apply_calibrated(rf, thr, f)
                    self.record(stage="calibration", protocol=protocol, area="pooled", fold=str(ty), method=self.H_POOLED, threshold=thr)
                    if protocol == "strict" and c["WHOLE_AREA_EVAL"]:
                        for a in {p["area"] for p in tst}:
                            for s1d in sorted({p["s1d"] for p in tst if p["area"] == a}):
                                self._whole_area_adaptive(a, s1d, self.H_POOLED, R[a], pri[a][0], pri[a][1], protocol, rf, thr)
                for vname in self.POOLED:
                    rf, _ = self.fit_variant(vname, trn, Ftr, rng)
                    for p, f in zip(tst, Fte):
                        out_pred.setdefault((protocol, p["area"], p["s1d"], p["y"], p["x"]), {})[vname] = self.apply_variant(vname, rf, f)
                    if protocol == "strict" and c["WHOLE_AREA_EVAL"]:
                        for a in {p["area"] for p in tst}:
                            for s1d in sorted({p["s1d"] for p in tst if p["area"] == a}):
                                self._whole_area(a, s1d, vname, rf, pri[a][0], protocol, pri[a][1])
        self.sar_pred = out_pred
        methods = sorted({m for v in out_pred.values() for m in v})
        summary = []
        for protocol in ("paper", "strict"):
            for m in methods:
                for a in c["AREAS"] + ["ALL"]:
                    keys = [k for k in out_pred if k[0] == protocol and (a == "ALL" or k[1] == a) and m in out_pred[k]]
                    if not keys:
                        continue
                    pooled, mean, _ = M.patch_scores([self._ref_of(k) for k in keys], [out_pred[k][m] for k in keys], 2, pos=1)
                    row = dict(stage="sar_llow", protocol=protocol, area=a, method=m, n_patches=len(keys), **pooled,
                               mean_patch_f1=mean.get("f1_pos"), mean_patch_miou=mean.get("miou"))
                    self.record(**row); summary.append(row)
        # sensitivity to the S1-S2 date gap of the reference labels
        gap = {(p["area"], p["s1d"], p["y"], p["x"]): p["gap_days"] for p in self.sar_patches}
        for protocol in ("paper", "strict"):
            for m in methods:
                for lo, hi in ((0, 1), (2, 99)):
                    keys = [k for k in out_pred if k[0] == protocol and m in out_pred[k] and lo <= gap[k[1:]] <= hi]
                    if keys:
                        pooled, _, _ = M.patch_scores([self._ref_of(k) for k in keys], [out_pred[k][m] for k in keys], 2, pos=1)
                        row = dict(stage="sar_llow", protocol=protocol, area=f"ALL gap {lo}-{min(hi, 3)}d", method=m, n_patches=len(keys), **pooled)
                        self.record(**row); summary.append(row)
        df = pd.DataFrame(summary)
        df.to_csv(os.path.join(self.res, "sar_llow_results.csv"), index=False)
        pd.DataFrame(self.area_rows).to_csv(os.path.join(self.res, "whole_area_llow.csv"), index=False)
        return df

    def _whole_area(self, a, s1d, vname, rf, prior, protocol, prior_mt=None):
        A = self.A[a]
        s2d = dict(A["pairs_s1"]).get(s1d)
        f = self.sar_feats(a, s1d, prior=prior, prior_mt=prior_mt)
        pred = self.apply_variant(vname, rf, f)
        row = dict(protocol=protocol, area=a, s1_date=s1d, method=vname, pred_km2=pred.sum() * 1e-4)
        if s2d:
            lc = A["s2"]["lc"][s2d]
            ref = Lb.llow_reference(lc, A["s2"]["domain"], Lb.sea_mask(A["dem"]))
            ref[~A["s1"][s1d]["valid"]] = IGNORE
            ok = ref != IGNORE
            row.update(s2_date=s2d, ref_km2=(ref == 1).sum() * 1e-4, valid_frac=float(ok.mean()),
                       pred_km2_valid=(pred.astype(bool) & ok).sum() * 1e-4,
                       **{f"whole_{k}": v for k, v in M.scores(M.confusion(ref, pred, 2)).items() if k in ("f1_pos", "iou_pos", "miou", "acc")})
        self.area_rows.append(row)

    def _ref_of(self, key):
        protocol, a, s1d, y, x = key
        for p in self.sar_patches:
            if p["area"] == a and p["s1d"] == s1d and p["y"] == y and p["x"] == x:
                return p["ref"]

    # ------------------------------------------------------------- stage 5: time series (Fig. 9) and degree days (Fig. 10, Table 1)
    def time_series(self):
        """Fig. 9 analogue: LLOW area on every S1 date with (i) the paper method (per-area
        RF + hard mask, trained on all labelled patches) and (ii) the improved method S1
        (training-free); plus the S2-reference area on every usable S2 date."""
        c = self.c
        rng = np.random.default_rng(c["SEED"] + 23)
        pats = self.sar_patches
        pri = {a: (self.potential(a, "paper"), self.potential_mt(a, "paper")) for a in c["AREAS"]}
        Fp = [self.patch_feats(p, *pri[p["area"]]) for p in pats]
        rows = []
        for a in c["AREAS"]:
            idx = [i for i, p in enumerate(pats) if p["area"] == a]
            if not idx:
                continue
            A = self.A[a]
            A["s1_all"] = F.fetch_s1(self.work, a, A["s1_dates"], tag="all", log=self.log)
            a0, _ = self.fit_variant(self.WHOLE_AREA[0], [pats[i] for i in idx], [Fp[i] for i in idx], rng)
            R_ts = self._region(a, *pri[a], ("timeseries",))
            w_key = self.G_METHODS[self.PRIMARY][0]
            for s1d in sorted(A["s1_all"]):
                f = self.sar_feats(a, s1d, prior=pri[a][0], prior_mt=pri[a][1])
                if f["valid"].mean() < 0.5:
                    continue
                rows.append(dict(area=a, date=s1d, source="S1", method=self.WHOLE_AREA[0], km2=self.apply_variant(self.WHOLE_AREA[0], a0, f).sum() * 1e-4))
                if self.c["ADAPTIVE"]:
                    W = self._adaptive_full(a, s1d, R_ts)
                    region = R_ts["hard"] if self.G_METHODS[self.PRIMARY][1] == "pot" else R_ts["zone"]
                    rows.append(dict(area=a, date=s1d, source="S1", method=self.PRIMARY,
                                     km2=(W[w_key] & region & W["valid"]).sum() * 1e-4))
            sea = Lb.sea_mask(A["dem"])
            for d, lc in A["s2"]["lc"].items():
                if A["s2"]["sza"][d] < c["MAX_SZA"] and (lc != IGNORE).mean() > 0.8:
                    rows.append(dict(area=a, date=d, source="S2 reference", method="reference",
                                     km2=(Lb.llow_reference(lc, A["s2"]["domain"], sea) == 1).sum() * 1e-4))
            self.log(f"[timeseries] {a}: {len(A['s1_all'])} S1 dates")
        ts = pd.DataFrame(rows)
        ts["date"] = pd.to_datetime(ts["date"])
        ts = ts.sort_values(["area", "method", "date"]).reset_index(drop=True)
        # paper Sect. 3.3 discards "underestimated" scenes without a stated rule; ours:
        # drop a date if its area is < 50% of the rolling median of its 2+2 neighbours (same season)
        ts["discard"] = False
        for (a, m), g in ts[ts.source == "S1"].groupby(["area", "method"]):
            for yr, gy in g.groupby(g.date.dt.year):
                v = gy.km2.values
                med = pd.Series(v).rolling(5, center=True, min_periods=3).median().values
                ts.loc[gy.index, "discard"] = v < 0.5 * med
        ts.to_csv(os.path.join(self.res, "llow_timeseries.csv"), index=False)
        self.ts = ts
        return ts

    def temperature(self):
        """Daily ERA5-Land 2 m temperature at each area centre (Open-Meteo archive API).
        Paper: ERA5-Land for CWM and SO, station data for LH (Zhongshan) and VH (Davis)."""
        import urllib.request
        rows = []
        for a in self.c["AREAS"]:
            lat, lon = D.AREAS[a]["lat"], D.AREAS[a]["lon"]
            y0, y1 = min(self.c["S1_YEARS"]) - 1, max(self.c["S1_YEARS"])
            url = (f"https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}"
                   f"&start_date={y0}-11-01&end_date={y1}-04-30&daily=temperature_2m_mean&models=era5_land&timezone=UTC")
            try:
                js = json.loads(urllib.request.urlopen(url, timeout=120).read())
                for d, t in zip(js["daily"]["time"], js["daily"]["temperature_2m_mean"]):
                    rows.append(dict(area=a, date=d, t2m=t))
            except Exception as e:
                self.log(f"[temperature] {a}: download failed ({e}); degree-day analysis skipped")
        T = pd.DataFrame(rows)
        if len(T):
            T["date"] = pd.to_datetime(T["date"])
            T.to_csv(os.path.join(self.res, "era5land_t2m.csv"), index=False)
        self.T = T
        return T

    def degree_days(self):
        """Eqs. (6)-(7): PDD/NDD summed from 1 Nov of the previous year; R^2 of a
        linear fit of LLOW area on PDD over the growth phase (start -> max) and on
        NDD over the decline phase (max -> following min)."""
        from scipy.stats import linregress
        if not len(getattr(self, "T", [])):
            return pd.DataFrame()
        rows = []
        T = self.T.copy()
        T["season"] = np.where(T.date.dt.month >= 11, T.date.dt.year + 1, T.date.dt.year)
        T = T.sort_values("date")
        T["pdd"] = T.groupby(["area", "season"]).t2m.transform(lambda s: s.clip(lower=0).cumsum())
        T["ndd"] = T.groupby(["area", "season"]).t2m.transform(lambda s: s.clip(upper=0).cumsum())
        ts = self.ts[(self.ts.source == "S1") & ~self.ts.discard]
        for (a, m), g in ts.groupby(["area", "method"]):
            for yr, gy in g.groupby(g.date.dt.year):
                gy = gy.merge(T[(T.area == a)][["date", "pdd", "ndd"]], on="date", how="inner").sort_values("date")
                if len(gy) < 5 or gy.km2.max() <= 0:
                    continue
                imax = int(np.argmax(gy.km2.values))
                grow, dec = gy.iloc[: imax + 1], gy.iloc[imax:]
                imin = int(np.argmin(dec.km2.values)); dec = dec.iloc[: imin + 1]
                r = dict(area=a, method=m, year=int(yr), max_km2=float(gy.km2.max()), peak_date=str(gy.date.iloc[imax].date()))
                if len(grow) >= 3 and grow.pdd.std() > 0:
                    r["R2_PDD_growth"] = linregress(grow.pdd, grow.km2).rvalue ** 2
                if len(dec) >= 3 and dec.ndd.std() > 0:
                    lr = linregress(dec.ndd, dec.km2); r["R2_NDD_decline"] = lr.rvalue ** 2; r["p_NDD"] = lr.pvalue
                rows.append(r)
        dd = pd.DataFrame(rows)
        dd.to_csv(os.path.join(self.res, "degree_day_r2.csv"), index=False)
        return dd


# Paper Table 1: R^2 of LLOW area vs NDD, decline phase (values copied from the PDF)
PAPER_TABLE1 = {
    2017: dict(CWM=0.52, LH=0.95, VH=0.72),
    2018: dict(CWM=0.84, LH=0.94, VH=0.85),
    2019: dict(CWM=0.73, LH=0.75, VH=0.82),
    2020: dict(CWM=0.88, LH=0.85, VH=0.78, SO=0.78),
    2021: dict(CWM=0.57, LH=0.59, VH=0.86, SO=0.97),
}
# Paper Sect. 4.2 / abstract accuracy figures
PAPER_ACC = {
    "unet": dict(acc=0.93, f1=0.90, miou=0.82),
    "llow": dict(acc=0.94, f1=0.89, miou=0.81),
    "llow_mIoU_per_area": dict(CWM=0.82, LH=0.81, VH=0.83, SO=0.90),
    "llow_F1_range": (0.88, 0.95),
    "LH_mIoU_before_mask": 0.29, "LH_mIoU_after_mask": 0.74,
}


def summary_tables(R, df, dd=None):
    """Paper-vs-ours table (markdown + csv). Paper numbers are from the PDF; ours from this run."""
    rows = []
    u = pd.DataFrame([r for r in R.rows if r.get("stage") == "unet"])

    def um(split_prefix, method="U-Net (paper)"):
        if "split" not in u:
            return None
        s = u[u.split.str.startswith(split_prefix) & (u.method == method)]
        return s[["acc", "f1_pos", "f1_macro", "miou"]].mean() if len(s) else None

    for label, sp in (("paper protocol (augment, then split)", "augment"), ("strict: unseen patches", "patch-split"), ("strict: unseen area", "leave-area-out")):
        m = um(sp)
        if m is not None:
            rows.append(dict(item=f"U-Net land cover, {label}", paper_acc=0.93, paper_f1=0.90, paper_miou=0.82,
                             ours_acc=m.acc, ours_f1_water=m.f1_pos, ours_f1_macro=m.f1_macro, ours_miou=m.miou))
    a = df[df.area == "ALL"]
    for prot in ("paper", "strict"):
        for meth, nm in (("A0 paper: RF[HH,angle]->water AND hard mask", "LLOW model (paper method)"),
                         ("Otsu threshold AND hard mask", "LLOW, Otsu + paper mask (baseline)"),
                         ("S1 scene-adaptive Otsu (whole scene) replaces the RF, AND potential mask", "LLOW model (round-2 improvement S1, primary)"),
                         ("R4 seeded growth: scene-Otsu-in-mask seeds -> KI temporal-vote zone water", "LLOW model (round-2 R4 seeded growth)"),
                         ("H+ pooled across areas (= H)", "LLOW model (round-2 calibrated RF H+)")):
            s = a[(a.protocol == prot) & (a.method == meth)]
            if len(s):
                s = s.iloc[0]
                rows.append(dict(item=f"{nm}, {prot} protocol", paper_acc=0.94, paper_f1=0.89, paper_miou=0.81,
                                 ours_acc=s.acc, ours_f1_water=s.f1_pos, ours_f1_macro=s.f1_macro, ours_miou=s.miou))
    lh = df[(df.area == "LH") & (df.protocol == "paper")]
    for meth, pv in (("SAR-only RF (before mask)", 0.29), ("A0 paper: RF[HH,angle]->water AND hard mask", 0.74)):
        s = lh[lh.method == meth]
        if len(s):
            rows.append(dict(item=f"LH mIoU, {'before' if pv < 0.5 else 'after'} potential mask", paper_miou=pv, ours_miou=s.iloc[0].miou))
    for ar, pv in PAPER_ACC["llow_mIoU_per_area"].items():
        for prot in ("paper", "strict"):
            s = df[(df.area == ar) & (df.protocol == prot) & (df.method == "A0 paper: RF[HH,angle]->water AND hard mask")]
            if len(s):
                rows.append(dict(item=f"{ar} LLOW mIoU, paper method, {prot} protocol", paper_miou=pv, ours_miou=s.iloc[0].miou))
    if dd is not None and len(dd):
        for ar in R.c["AREAS"]:
            pv = [PAPER_TABLE1[y][ar] for y in PAPER_TABLE1 if ar in PAPER_TABLE1[y]]
            for meth in ("A0 paper: RF[HH,angle]->water AND hard mask",
                         "S1 scene-adaptive Otsu (whole scene) replaces the RF, AND potential mask"):
                s = dd[(dd.area == ar) & (dd.method == meth)]
                if len(s) and "R2_NDD_decline" in s:
                    rows.append(dict(item=f"{ar} mean R² (area vs NDD, decline), {meth.split()[0]}", paper_r2=np.mean(pv) if pv else np.nan,
                                     ours_r2=s.R2_NDD_decline.mean()))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(R.res, "paper_vs_ours.csv"), index=False)
    with open(os.path.join(R.res, "paper_vs_ours.md"), "w") as f:
        f.write(t.round(3).to_markdown(index=False))
    return t


def bootstrap_ci(R, protocol, methods, baseline, n_boot=1000, seed=0):
    """Patch-level bootstrap: 95% CI of pooled F1 for each method and of the paired
    difference to `baseline` (same resampled patches). Returns DataFrame."""
    rng = np.random.default_rng(seed)
    keys = [k for k in R.sar_pred if k[0] == protocol and all(m in R.sar_pred[k] for m in methods + [baseline])]
    if not keys:
        return pd.DataFrame()
    cms = {m: np.stack([M.confusion(R._ref_of(k), R.sar_pred[k][m], 2) for k in keys]) for m in methods + [baseline]}

    def f1(cm):
        tp, fp, fn = cm[1, 1], cm[0, 1], cm[1, 0]
        return 2 * tp / max(2 * tp + fp + fn, 1)

    idx = rng.integers(0, len(keys), (n_boot, len(keys)))
    rows = []
    fb = np.array([f1(cms[baseline][i].sum(0)) for i in idx])
    for m in methods:
        fm = np.array([f1(cms[m][i].sum(0)) for i in idx])
        d = fm - fb
        rows.append(dict(protocol=protocol, method=m, baseline=baseline, n_patches=len(keys),
                         f1=f1(cms[m].sum(0)), f1_lo=np.percentile(fm, 2.5), f1_hi=np.percentile(fm, 97.5),
                         diff=f1(cms[m].sum(0)) - f1(cms[baseline].sum(0)),
                         diff_lo=np.percentile(d, 2.5), diff_hi=np.percentile(d, 97.5), p_le0=float((d <= 0).mean())))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(R.res, f"bootstrap_{protocol}.csv"), index=False)
    return out
