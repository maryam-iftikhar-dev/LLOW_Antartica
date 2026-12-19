"""Paper workflow (Fig. 2) plus the comparison methods.

Landsat branch:  U-Net (3 classes) -> BFS -> LLOW per Landsat date
                 -> potential LLOW (pixel is LLOW in >= 2 dates) -> 10 m + 20 m buffer
SAR branch:      RF on [HH dB, incidence angle] -> open water -> AND potential mask = LLOW
"""
import numpy as np
from scipy import ndimage as ndi

from .labels import ICE, WATER, ROCK, IGNORE, bfs_landlocked

# ----------------------------------------------------------------- Landsat helpers
def landsat_input(sr):
    """(7,H,W) reflectance -> network input. NaN -> 0, clipped to [0, 1.2]. (Normalisation unstated.)"""
    x = np.nan_to_num(sr, nan=0.0)
    return np.clip(x, 0, 1.2).astype(np.float32)


def ndwi_landsat(sr):
    g, n = sr[2], sr[4]
    with np.errstate(divide="ignore", invalid="ignore"):
        return (g - n) / (g + n)


def threshold_landcover_landsat(sr, ndwi_t=0.15, ndsi_t=0.4, nir_max=0.12, swir_max=0.03):
    """Baseline: spectral-threshold 3-class map on Landsat (same physics as the S2 rule,
    no slope term). Bands: 0 coastal,1 blue,2 green,3 red,4 nir,5 swir1,6 swir2."""
    g, n, s1 = sr[2], sr[4], sr[5]
    with np.errstate(divide="ignore", invalid="ignore"):
        ndwi = (g - n) / (g + n)
        ndsi = (g - s1) / (g + s1)
    lab = np.full(g.shape, ROCK, np.uint8)
    lab[ndsi > ndsi_t] = ICE
    lab[(ndwi > ndwi_t) & (n < nir_max) & (s1 < swir_max)] = WATER
    lab[~np.isfinite(g)] = IGNORE
    return lab


# ----------------------------------------------------------------- U-Net inference (Sect. 3.1)
def unet_predict_scene(model, sr, device="cpu", tile=300, keep=250, up=1024, batch=4):
    """Overlap-tile inference as in the paper: 300x300 tiles, NN-upsampled to
    1024x1024, predicted, NN-downsampled back, central 250x250 kept.
    Returns (labels uint8, prob float32 (3,H,W))."""
    import torch
    import torch.nn.functional as F
    model.eval()
    x = landsat_input(sr)
    C, H, W = x.shape
    m = (tile - keep) // 2
    xp = np.pad(x, ((0, 0), (m, m + keep), (m, m + keep)), mode="reflect")
    prob = np.zeros((3, H + keep, W + keep), np.float32)
    coords = [(i, j) for i in range(0, H, keep) for j in range(0, W, keep)]
    with torch.no_grad():
        for b in range(0, len(coords), batch):
            cs = coords[b:b + batch]
            t = torch.from_numpy(np.stack([xp[:, i:i + tile, j:j + tile] for i, j in cs])).to(device)
            if up and up != tile:
                t = F.interpolate(t, size=(up, up), mode="nearest")
            p = torch.softmax(model(t), 1)
            if up and up != tile:
                p = F.interpolate(p, size=(tile, tile), mode="nearest")
            p = p.cpu().numpy()
            for k, (i, j) in enumerate(cs):
                prob[:, i:i + keep, j:j + keep] = p[k, :, m:m + keep, m:m + keep]
    prob = prob[:, :H, :W]
    lab = prob.argmax(0).astype(np.uint8)
    lab[~np.isfinite(sr[2])] = IGNORE
    return lab, prob


# ----------------------------------------------------------------- potential LLOW (Sect. 3.3)
def landsat_llow(lc30, cloud=None):
    lc = lc30.copy()
    if cloud is not None:
        lc[cloud] = IGNORE  # clouds are passable for BFS, never LLOW
    return bfs_landlocked(lc)


def potential_mask(llow_list, min_count=2, buffer_m=20, res_out=10, res_in=30):
    """Pixels LLOW in >= min_count Landsat results, resampled to 10 m (NN), then
    buffered by buffer_m (paper: 20 m = 2 pixels at 10 m)."""
    cnt = np.sum(np.stack(llow_list).astype(np.int16), 0)
    pot30 = cnt >= min_count
    f = res_in // res_out
    pot10 = np.kron(pot30, np.ones((f, f), bool))
    r = int(round(buffer_m / res_out))
    if r > 0:
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        pot10 = ndi.binary_dilation(pot10, structure=(xx ** 2 + yy ** 2) <= r * r)
    return pot10, cnt


def fit_shape(a, shape, fill=0):
    """Crop/pad a 10 m array (e.g. upsampled from 30 m) to the 10 m grid shape."""
    out = np.full(shape, fill, a.dtype)
    h, w = min(shape[0], a.shape[0]), min(shape[1], a.shape[1])
    out[:h, :w] = a[:h, :w]
    return out


# ----------------------------------------------------------------- SAR baselines
def otsu_water(hh_db, valid=None):
    from skimage.filters import threshold_otsu
    v = hh_db[np.isfinite(hh_db)] if valid is None else hh_db[valid & np.isfinite(hh_db)]
    t = threshold_otsu(v)
    return np.nan_to_num(hh_db, nan=99) < t, t


def rf_features(rec, kind="paper", extra=None):
    """paper: [HH dB, incidence angle] (Sect. 3.2)."""
    f = [rec["hh_db"], rec["angle"]]
    if extra is not None:
        f += list(extra)
    return np.stack([np.nan_to_num(a, nan=0.0) for a in f], -1).astype(np.float32)


# ----------------------------------------------------------------- scene-adaptive thresholds (IMPROVEMENT G)
def otsu_threshold(v, bins=256):
    from skimage.filters import threshold_otsu
    v = v[np.isfinite(v)]
    return float(threshold_otsu(v, nbins=bins)) if v.size else np.nan


def ki_threshold(v, bins=256):
    """Kittler & Illingworth (1986) minimum-error threshold: fits two Gaussians to the
    histogram; widely used for SAR water mapping because the water mode is narrow and skewed."""
    v = v[np.isfinite(v)]
    if v.size < 50:
        return np.nan
    lo, hi = np.percentile(v, [0.5, 99.5])
    h, e = np.histogram(np.clip(v, lo, hi), bins=bins, range=(lo, hi))
    h = h / h.sum()
    c = (e[:-1] + e[1:]) / 2
    P1 = np.cumsum(h); P2 = 1 - P1
    m1 = np.cumsum(h * c); s1 = np.cumsum(h * c * c)
    M, S2 = m1[-1], s1[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        mu1 = m1 / P1; mu2 = (M - m1) / P2
        v1 = s1 / P1 - mu1 ** 2; v2 = (S2 - s1) / P2 - mu2 ** 2
        J = 1 + P1 * np.log(v1) + P2 * np.log(v2) - 2 * (P1 * np.log(P1) + P2 * np.log(P2))
    J[(P1 < 1e-3) | (P2 < 1e-3) | ~(v1 > 1e-6) | ~(v2 > 1e-6)] = np.inf
    return float(c[int(np.argmin(J))]) if np.isfinite(J).any() else np.nan
