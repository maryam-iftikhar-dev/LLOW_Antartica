"""Data access for the LLOW reproduction.

All imagery comes from the Microsoft Planetary Computer STAC catalogue
(no login needed) and is reprojected onto one Antarctic Polar Stereographic
grid (EPSG:3031) per study area. The 10 m grid (Sentinel-1/2) nests exactly
inside the 30 m grid (Landsat): every 30 m pixel is a 3x3 block of 10 m pixels.

Deviations from the paper (forced by data availability):
  * Landsat Collection 2 Level-2 surface reflectance instead of Collection 1
    (C1 is retired, and Landsat 9 never had a C1).
  * Sentinel-1 radiometrically terrain-corrected gamma0 (PC `sentinel-1-rtc`)
    instead of SNAP-processed sigma0. Same IW GRD HH descending scenes.
"""
from __future__ import annotations

import os
import re
import io
import json
import hashlib
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np
import pyproj

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"

# Study-area centres are the coordinates given in Sect. 2.1 of the paper.
# Box sizes (km) are our choice: the paper's rectangular boundaries are not
# published. They are sized from the ice-free areas quoted in Sect. 2.1.
AREAS = {
    "CWM": dict(lat=-64.03, lon=-57.71, w_km=10, h_km=8),
    "LH":  dict(lat=-69.41, lon=76.23, w_km=24, h_km=10),
    "VH":  dict(lat=-68.58, lon=78.18, w_km=24, h_km=24),
    "SO":  dict(lat=-70.76, lon=11.65, w_km=18, h_km=6),
}

_to3031 = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3031", always_xy=True)
_from3031 = pyproj.Transformer.from_crs("EPSG:3031", "EPSG:4326", always_xy=True)


@dataclass
class Grid:
    area: str
    x0: float  # left edge (m, EPSG:3031)
    y1: float  # top edge
    width_m: float
    height_m: float

    def shape(self, res):
        # odc-stac rounds partial pixels up; match it exactly
        return int(np.ceil(self.height_m / res - 1e-9)), int(np.ceil(self.width_m / res - 1e-9))

    def bounds(self):
        return (self.x0, self.y1 - self.height_m, self.x0 + self.width_m, self.y1)

    def lonlat_bbox(self, pad=0.02):
        xs = np.linspace(self.x0, self.x0 + self.width_m, 9)
        ys = np.linspace(self.y1 - self.height_m, self.y1, 9)
        X, Y = np.meshgrid(xs, ys)
        lon, lat = _from3031.transform(X, Y)
        return [lon.min() - pad, lat.min() - pad, lon.max() + pad, lat.max() + pad]

    def lonlat(self, res):
        h, w = self.shape(res)
        xs = self.x0 + (np.arange(w) + 0.5) * res
        ys = self.y1 - (np.arange(h) + 0.5) * res
        X, Y = np.meshgrid(xs, ys)
        return _from3031.transform(X, Y)


def area_grid(area: str) -> Grid:
    a = AREAS[area]
    cx, cy = _to3031.transform(a["lon"], a["lat"])
    w, h = a["w_km"] * 1000, a["h_km"] * 1000
    # snap to 30 m so the 10 m and 30 m grids nest
    x0 = np.floor((cx - w / 2) / 30) * 30
    y1 = np.ceil((cy + h / 2) / 30) * 30
    return Grid(area, float(x0), float(y1), float(w), float(h))


def _catalog():
    from pystac_client import Client
    import planetary_computer as pc
    return Client.open(STAC_URL, modifier=pc.sign_inplace)


def _load(items, bands, grid: Grid, res, resampling="nearest", dtype=None):
    import odc.stac
    ds = odc.stac.load(
        items, bands=bands, crs="EPSG:3031", resolution=res,
        x=(grid.x0, grid.x0 + grid.width_m), y=(grid.y1 - grid.height_m, grid.y1),
        groupby="solar_day", resampling=resampling, dtype=dtype,
        chunks=None, fail_on_error=False,
    )
    return ds


# ----------------------------------------------------------------- Landsat
LANDSAT_BANDS = ["coastal", "blue", "green", "red", "nir08", "swir16", "swir22"]  # OLI bands 1-7


def search_landsat(area, start, end, max_cloud=30):
    g = area_grid(area)
    s = _catalog().search(
        collections=["landsat-c2-l2"], bbox=g.lonlat_bbox(), datetime=f"{start}/{end}",
        query={"eo:cloud_cover": {"lt": max_cloud}, "platform": {"in": ["landsat-8", "landsat-9"]}},
    )
    return sorted(s.items(), key=lambda i: i.datetime)


def load_landsat(area, items):
    """Return dict date -> (7,H,W) float32 surface reflectance, NaN where missing/cloud.

    Paper: bands 1-7, nearest-neighbour resampling (Sect. 3.1)."""
    g = area_grid(area)
    ds = _load(items, LANDSAT_BANDS + ["qa_pixel"], g, 30, "nearest")
    out = {}
    for t in range(ds.sizes["time"]):
        arr = np.stack([ds[b].isel(time=t).values.astype(np.float32) for b in LANDSAT_BANDS])
        qa = ds["qa_pixel"].isel(time=t).values.astype(np.int64)
        nodata = (arr == 0).any(0) | (qa == 1)
        sr = arr * 2.75e-5 - 0.2  # C2 L2 scale/offset
        cloud = ((qa >> 3) & 1).astype(bool) | ((qa >> 1) & 1).astype(bool)  # cloud | dilated cloud
        sr[:, nodata] = np.nan
        date = str(np.datetime_as_string(ds.time.values[t], unit="D"))
        out[date] = dict(sr=sr, cloud=cloud & ~nodata, valid=~nodata)
    return out


# ----------------------------------------------------------------- Sentinel-1
def search_s1(area, start, end, product="rtc"):
    g = area_grid(area)
    col = "sentinel-1-rtc" if product == "rtc" else "sentinel-1-grd"
    s = _catalog().search(
        collections=[col], bbox=g.lonlat_bbox(), datetime=f"{start}/{end}",
        query={"sat:orbit_state": {"eq": "descending"}, "sar:polarizations": {"eq": ["HH"]}},
    )
    return sorted(s.items(), key=lambda i: i.datetime)


def _geoloc_grid(grd_item):
    """Incidence-angle tie points from the GRD product annotation XML."""
    import planetary_computer as pc
    import urllib.request
    href = pc.sign(grd_item.assets["schema-product-hh"].href)
    xml = urllib.request.urlopen(href, timeout=120).read()
    root = ET.fromstring(xml)
    pts = []
    for p in root.iter("geolocationGridPoint"):
        pts.append((float(p.find("longitude").text), float(p.find("latitude").text),
                    float(p.find("incidenceAngle").text)))
    return np.array(pts)


def incidence_angle(area, grd_items, res=10):
    """Interpolate incidence angle (deg) onto the area grid from all GRD slices of one date."""
    from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
    g = area_grid(area)
    pts = np.concatenate([_geoloc_grid(i) for i in grd_items])
    x, y = _to3031.transform(pts[:, 0], pts[:, 1])
    lon, lat = g.lonlat(res)
    X, Y = _to3031.transform(lon, lat)
    lin = LinearNDInterpolator(np.c_[x, y], pts[:, 2])
    ang = lin(X, Y)
    if np.isnan(ang).any():
        ang[np.isnan(ang)] = NearestNDInterpolator(np.c_[x, y], pts[:, 2])(X[np.isnan(ang)], Y[np.isnan(ang)])
    return ang.astype(np.float32)


def load_s1(area, items, with_angle=True):
    """Return dict date -> dict(hh_db=(H,W), angle=(H,W)). gamma0 HH in dB, 10 m."""
    g = area_grid(area)
    ds = _load(items, ["hh"], g, 10, "bilinear", dtype="float32")
    cat = _catalog() if with_angle else None
    out = {}
    for t in range(ds.sizes["time"]):
        lin = ds["hh"].isel(time=t).values.astype(np.float32)
        valid = np.isfinite(lin) & (lin > 0)
        db = np.full(lin.shape, np.nan, np.float32)
        db[valid] = 10 * np.log10(lin[valid])
        date = str(np.datetime_as_string(ds.time.values[t], unit="D"))
        rec = dict(hh_db=db, valid=valid)
        if with_angle:
            grd = list(cat.search(collections=["sentinel-1-grd"], bbox=g.lonlat_bbox(),
                                  datetime=f"{date}T00:00:00Z/{date}T23:59:59Z",
                                  query={"sat:orbit_state": {"eq": "descending"}}).items())
            rec["angle"] = incidence_angle(area, grd) if grd else np.full(db.shape, np.nan, np.float32)
        out[date] = rec
    return out


# ----------------------------------------------------------------- Sentinel-2 (reference labels)
S2_BANDS = ["B02", "B03", "B04", "B08", "B11", "B12", "SCL"]


def search_s2(area, start, end, max_cloud=20):
    g = area_grid(area)
    s = _catalog().search(collections=["sentinel-2-l2a"], bbox=g.lonlat_bbox(),
                          datetime=f"{start}/{end}", query={"eo:cloud_cover": {"lt": max_cloud}})
    return sorted(s.items(), key=lambda i: i.datetime)


def load_s2(area, items):
    g = area_grid(area)
    ds = _load(items, S2_BANDS, g, 10, "nearest")
    out = {}
    for t in range(ds.sizes["time"]):
        refl = np.stack([ds[b].isel(time=t).values.astype(np.float32) for b in S2_BANDS[:-1]])
        scl = ds["SCL"].isel(time=t).values
        valid = (refl > 0).all(0)
        # processing baseline >= 04.00 (25 Jan 2022) adds +1000 offset; our dates are before that
        refl = refl / 1e4
        refl[:, ~valid] = np.nan
        date = str(np.datetime_as_string(ds.time.values[t], unit="D"))
        out[date] = dict(refl=refl, scl=scl, valid=valid)
    return out


# ----------------------------------------------------------------- DEM
def load_dem(area, res=10):
    g = area_grid(area)
    items = list(_catalog().search(collections=["cop-dem-glo-90"], bbox=g.lonlat_bbox()).items())
    ds = _load(items, ["data"], g, res, "bilinear", dtype="float32")
    return ds["data"].isel(time=0).values


def slope_deg(dem, res=10):
    gy, gx = np.gradient(dem, res)
    return np.degrees(np.arctan(np.hypot(gx, gy))).astype(np.float32)


# ----------------------------------------------------------------- cache
def cached(path, fn, *a, **k):
    """np.savez cache for dict-of-dict-of-arrays results."""
    import pickle
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    r = fn(*a, **k)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(r, f, protocol=4)
    return r
