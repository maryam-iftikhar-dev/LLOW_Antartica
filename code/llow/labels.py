"""Reference labels and the paper's BFS landlocked filter.

The paper's hand-made labels are unpublished. Our reference labels are derived
from Sentinel-2 L2A (10 m), a sensor that none of the evaluated models sees,
with a fixed, documented rule. Every label set is written to a QC gallery so a
person can check it. Class codes everywhere:
    0 = ice/snow, 1 = open water, 2 = rock, 255 = ignore (cloud / no data)
"""
import numpy as np
from scipy import ndimage as ndi

ICE, WATER, ROCK, IGNORE = 0, 1, 2, 255

# Thresholds chosen on LH 2021-01-12 spectra (see notebook section "Reference labels").
S2_RULE = dict(ndwi_min=0.15, nir_max=0.12, swir_max=0.03, slope_max=8.0, ndsi_ice=0.4)


def s2_landcover(refl, scl, valid, slope, rule=S2_RULE):
    """refl: (6,H,W) B02,B03,B04,B08,B11,B12 reflectance."""
    B2, B3, B4, B8, B11, B12 = refl
    with np.errstate(divide="ignore", invalid="ignore"):
        ndwi = (B3 - B8) / (B3 + B8)
        ndsi = (B3 - B11) / (B3 + B11)
    water = (ndwi > rule["ndwi_min"]) & (B8 < rule["nir_max"]) & (B11 < rule["swir_max"]) & (slope < rule["slope_max"])
    ice = ~water & (ndsi > rule["ndsi_ice"])
    lab = np.full(B3.shape, ROCK, np.uint8)
    lab[ice] = ICE
    lab[water] = WATER
    # Sen2Cor's SCL cloud classes 8/9 fall on sunlit rock in Antarctica
    # (B11 ~0.35), so clouds are found with a brightness rule instead:
    # bright in the visible AND bright in SWIR (snow is dark in SWIR, rock is dark in the visible).
    cloud = (B3 > 0.35) & (B11 > 0.15)
    bad = ~valid | cloud | ~np.isfinite(B3) | (B3 <= 0)
    lab[bad] = IGNORE
    return lab


def rock_domain(lc_stack, min_count=None, close_px=5, sea=None):
    """Fixed per-area 'ice-free domain': pixels that are rock in >= min_count
    scenes, closed with a disk of close_px pixels, holes filled. Lakes sit in
    holes/depressions of this domain."""
    from skimage.morphology import disk
    from scipy.ndimage import binary_closing
    if min_count is None:  # areas with few clear scenes (CWM) cannot require 2 observations
        min_count = 2 if len(lc_stack) >= 4 else 1
    cnt = np.zeros(lc_stack[0].shape, np.int16)
    for lc in lc_stack:
        cnt += (lc == ROCK)
    rock = cnt >= min_count
    dom = ndi.binary_fill_holes(binary_closing(rock, structure=disk(close_px)))
    if sea is not None:
        dom &= ~sea
    return dom


def sea_mask(dem):
    """Copernicus DEM sets the ocean (incl. fjords) to exactly 0 m; below-sea-level
    saline lakes (e.g. Vestfold Hills) are negative and are NOT sea."""
    return ndi.binary_dilation(dem == 0, iterations=1)


def llow_reference(lc, domain, sea=None):
    """Reference LLOW (1), other (0), ignore (255): open water inside the rock
    domain, excluding water bodies that lie mostly on DEM sea."""
    water = lc == WATER
    if sea is not None:
        lab, n = ndi.label(water, structure=np.ones((3, 3)))
        if n:
            on_sea = ndi.sum(sea, lab, index=np.arange(1, n + 1)) / np.maximum(ndi.sum(np.ones_like(sea), lab, index=np.arange(1, n + 1)), 1)
            water = water & ~np.r_[False, on_sea >= 0.5][lab]
    lab, n = ndi.label(water, structure=np.ones((3, 3)))
    if n:
        inside = ndi.sum(domain, lab, index=np.arange(1, n + 1))
        size = ndi.sum(np.ones_like(domain), lab, index=np.arange(1, n + 1))
        keep = np.r_[False, inside / np.maximum(size, 1) >= 0.5]  # sea/ice-sheet water that only grazes the domain is dropped
        water = keep[lab]
    out = (water & domain).astype(np.uint8)
    out[lc == IGNORE] = IGNORE
    return out


def bfs_landlocked(lc, connectivity=8):
    """Paper Sect. 3.3: flood-fill (BFS) from the image border through every
    non-rock pixel; whatever is reached (sea, ice sheet, glacier lakes, rivers)
    is removed. Open water that survives is enclosed by rock -> LLOW.

    Ignore pixels (clouds) are treated as non-rock, i.e. passable, which is the
    conservative choice. Returns bool LLOW mask."""
    nonrock = lc != ROCK
    struct = ndi.generate_binary_structure(2, 2 if connectivity == 8 else 1)
    labels, n = ndi.label(nonrock, structure=struct)
    border = np.unique(np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    reached = np.isin(labels, border[border > 0])
    return (lc == WATER) & ~reached


def llow_label(lc):
    """Binary LLOW reference: 1 = LLOW, 0 = other, 255 = ignore."""
    out = bfs_landlocked(lc).astype(np.uint8)
    out[lc == IGNORE] = IGNORE
    return out


def to_30m(lab10, ignore=IGNORE):
    """Majority vote of each 3x3 block (10 m -> 30 m). A block is ignore if
    more than half its pixels are ignore."""
    H, W = lab10.shape
    h, w = H // 3, W // 3
    b = lab10[: h * 3, : w * 3].reshape(h, 3, w, 3).transpose(0, 2, 1, 3).reshape(h, w, 9)
    out = np.full((h, w), ignore, np.uint8)
    nig = (b == ignore).sum(-1)
    counts = np.stack([(b == c).sum(-1) for c in (ICE, WATER, ROCK)], -1)
    ok = nig <= 4
    out[ok] = counts[ok].argmax(-1)
    return out
