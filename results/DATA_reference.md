# Data

Everything is downloaded automatically from the **Microsoft Planetary Computer** STAC API
(`https://planetarycomputer.microsoft.com/api/stac/v1`). No account or API key is needed. The code
reprojects each source onto one EPSG:3031 grid per study area: 10 m for Sentinel-1/2, 30 m for Landsat,
with every 30 m pixel an exact 3 × 3 block of 10 m pixels.

| Source | Planetary Computer collection | Use | Paper's source |
|---|---|---|---|
| Landsat 8/9 OLI, bands 1–7 + QA | `landsat-c2-l2` (Collection 2, Level-2 surface reflectance) | U-Net input, potential LLOW mask | USGS, Collection 1 (retired; Landsat 9 never had C1) |
| Sentinel-1 IW, HH, descending | `sentinel-1-rtc` (terrain-corrected γ0) | SAR LLOW model | ASF GRD, processed in SNAP |
| Sentinel-1 GRD annotation XML | `sentinel-1-grd` (`schema-product-hh`) | incidence angle per pixel | SNAP |
| Sentinel-2 L2A | `sentinel-2-l2a` | **our reference labels** (not used by the paper) | — |
| Copernicus DEM 90 m | `cop-dem-glo-90` | slope, sea mask | same (terrain correction) |
| ERA5-Land daily 2 m temperature | Open-Meteo archive API (`archive-api.open-meteo.com`) | degree days | ERA5-Land (CWM, SO) + Zhongshan / Davis stations (LH, VH) |

Hosts the code contacts: `planetarycomputer.microsoft.com`, `landsateuwest.blob.core.windows.net`,
`sentinel1euwest.blob.core.windows.net`, `sentinel1euwestrtc.blob.core.windows.net`,
`sentinel2l2a01.blob.core.windows.net`, `elevationeuwest.blob.core.windows.net`, `archive-api.open-meteo.com`.

## Study areas

The centres are the coordinates in Sect. 2.1 of the paper. The box sizes are ours: the paper's rectangular
boundaries and "detailed polygon" masks are unpublished.

| Area | Centre | Box (km) |
|---|---|---|
| Clearwater Mesa (CWM) | 64.03° S, 57.71° W | 10 × 8 |
| Larsemann Hills (LH) | 69.41° S, 76.23° E | 24 × 10 |
| Vestfold Hills (VH) | 68.58° S, 78.18° E | 24 × 24 |
| Schirmacher Oasis (SO) | 70.76° S, 11.65° E | 18 × 6 |

## What is NOT available

* **The authors' labels.** Neither the 23 annotated Landsat patches nor the 46 annotated Sentinel-1 patches
  were published. You can request them from the corresponding author (gtshi@geo.ecnu.edu.cn).
* **The authors' output maps** (TPDC, doi:10.11888/Cryos.tpdc.300665) are "apply for access" and the server
  was unavailable when we tried (Dec 2026).

## Reference labels (ours)

From each Sentinel-2 L2A scene (10 m), each pixel gets one class:

* **water:** NDWI(B3, B8) > 0.15 and B8 < 0.12 and B11 < 0.03 and DEM slope < 8°
* **ice/snow:** NDSI(B3, B11) > 0.4, otherwise **rock**
* **cloud → ignore:** B3 > 0.35 and B11 > 0.15. Sen2Cor's SCL cloud classes are not used, because they flag
  sunlit rock (B11 ≈ 0.35).
* **Scene filters:** scenes with mean solar zenith ≥ 75° are dropped, because shaded snow passes the water
  rule at low sun.

**LLOW reference** = water inside a fixed per-area *rock domain* (rock in ≥ 2 clear scenes, or ≥ 1 where fewer than 4 clear scenes exist, as for CWM; closed with a
50 m disk, holes filled), excluding water bodies lying mostly on DEM sea (Copernicus DEM ocean = 0 m;
below-sea-level saline lakes such as Deep Lake keep negative heights and stay in).

Pairing with the images being evaluated:

* **Sentinel-1 test dates:** Sentinel-2 within ±1 day (`PAIR_MAX_DAYS=1`, the setting of the Kaggle run; the paper says only
  "closest dates"). This gave 37 SAR patches, all from 2019–2021.
* **Landsat U-Net labels:** Sentinel-2 within ±3 days, Landsat box cloud < 50 %.

Every number in this repository is measured against these labels, not against the authors'.

## Caching

The first run writes `work/<AREA>/*.npz`: per-year Landsat and Sentinel-2 caches, Sentinel-1 for the paired
dates (plus neighbouring passes within ±7 days) and the full time series, and the DEM. On Kaggle, save `/kaggle/working/work` as a
dataset and attach it to skip all downloads; the notebook finds it automatically.
