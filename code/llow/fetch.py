"""Download-and-cache stage. Everything is stored per area in WORK/<area>/ as
compressed .npz so the expensive downloads run once."""
import os
import json
import time
import numpy as np

from . import data as D
from . import labels as Lb


def _p(work, area, name):
    d = os.path.join(work, area)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, name)


def _retry(fn, *a, tries=3, **k):
    for t in range(tries):
        try:
            return fn(*a, **k)
        except Exception as e:
            if t == tries - 1:
                print("   failed:", repr(e)[:200])
                return None
            time.sleep(5 * (t + 1))


WORKERS = int(os.environ.get("LLOW_WORKERS", "6"))


def _pmap(fn, args, workers=None):
    """Thread-parallel map for I/O-bound downloads; preserves order, drops failures."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(workers or WORKERS) as ex:
        return list(ex.map(lambda a: _retry(fn, *a), args))


def fetch_dem(work, area):
    p = _p(work, area, "dem.npy")
    if not os.path.exists(p):
        np.save(p, D.load_dem(area))
    return np.load(p)


def fetch_s2(work, area, years, log=print):
    """S2 land cover (uint8) for every Jan-Apr scene, cached per year, plus the rock
    domain built from all requested years."""
    slope = None
    lc, sza = {}, {}
    for yr in years:
        p = _p(work, area, f"s2lc_{yr}.npz")
        if os.path.exists(p):
            z = np.load(p, allow_pickle=True)
            lc.update(z["lc"].item()); sza.update(z["sza"].item()); continue
        if slope is None:
            slope = D.slope_deg(fetch_dem(work, area))
        ylc, ysza = {}, {}
        items = _retry(D.search_s2, area, f"{yr}-01-01", f"{yr}-04-30") or []
        ds = sorted({i.datetime.date() for i in items})
        groups = [[i for i in items if i.datetime.date() == d] for d in ds]
        loaded = _pmap(D.load_s2, [(area, g) for g in groups], workers=3)  # S2 scenes are large
        for its, s2 in zip(groups, loaded):
            if not s2:
                continue
            for k, r in s2.items():
                ylc[k] = Lb.s2_landcover(r["refl"], r["scl"], r["valid"], slope)
                ysza[k] = float(np.mean([i.properties.get("s2:mean_solar_zenith", 90) for i in its]))
                log(f"  S2 {area} {k} sza {ysza[k]:.0f} valid {(ylc[k] != 255).mean():.2f}")
        np.savez_compressed(p, lc=np.array(ylc, dtype=object), sza=np.array(ysza, dtype=object))
        lc.update(ylc); sza.update(ysza)
    good = [lc[k] for k in lc if (lc[k] != 255).mean() > 0.8 and sza[k] < 75]
    dom = Lb.rock_domain(good, sea=Lb.sea_mask(fetch_dem(work, area))) if good else np.zeros(D.area_grid(area).shape(10), bool)
    return dict(lc=lc, domain=dom, sza=sza)


def fetch_landsat(work, area, years, max_cloud=20, log=print):
    """All Jan-Apr Landsat 8/9 scenes (float16 reflectance, QA cloud mask), cached per year."""
    out = {}
    for yr in years:
        p = _p(work, area, f"landsat_c{max_cloud}_{yr}.npz")
        if os.path.exists(p):
            out.update(np.load(p, allow_pickle=True)["d"].item()); continue
        got = {}
        items = _retry(D.search_landsat, area, f"{yr}-01-01", f"{yr}-04-30", max_cloud) or []
        ds = sorted({i.datetime.date() for i in items})
        loaded = _pmap(D.load_landsat, [(area, [i for i in items if i.datetime.date() == d]) for d in ds])
        for ls in loaded:
            if not ls:
                continue
            for k, r in ls.items():
                if r["valid"].mean() < 0.3:
                    continue  # scene barely touches the box
                got[k] = dict(sr=r["sr"].astype(np.float16), cloud=r["cloud"], valid=r["valid"])
                log(f"  L8 {area} {k} valid {r['valid'].mean():.2f} cloud {r['cloud'][r['valid']].mean():.2f}")
        np.savez_compressed(p, d=np.array(got, dtype=object))
        out.update(got)
    return out


def fetch_s1(work, area, dates, tag="paired", with_angle=True, log=print):
    """Sentinel-1 RTC HH (dB, float16) + incidence angle for the given dates."""
    p = _p(work, area, f"s1_{tag}.npz")
    have = np.load(p, allow_pickle=True)["d"].item() if os.path.exists(p) else {}
    todo = [d for d in sorted(set(dates)) if d not in have]

    def one(d):
        items = D.search_s1(area, d, d)
        return D.load_s1(area, items, with_angle=with_angle) if items else {}

    for b in range(0, len(todo), 2 * WORKERS):
        for r in _pmap(one, [(d,) for d in todo[b:b + 2 * WORKERS]]):
            for k, rec in (r or {}).items():
                have[k] = dict(hh_db=rec["hh_db"].astype(np.float16), valid=rec["valid"],
                               angle=rec.get("angle", np.zeros(1, np.float32)).astype(np.float16))
                log(f"  S1 {area} {k} valid {rec['valid'].mean():.2f}")
        np.savez_compressed(p, d=np.array(have, dtype=object))
    np.savez_compressed(p, d=np.array(have, dtype=object))
    return have


def fetch_s1_winter(work, area, years, n_dates=4, log=print):
    """Improvement input: per season, median HH (dB) of up to n_dates descending
    scenes from the preceding austral winter (Jun-Aug of year-1). Cached per season."""
    out = {}
    for yr in years:
        p = _p(work, area, f"s1_winter_{yr}_n{n_dates}.npy")
        if os.path.exists(p):
            out[yr] = np.load(p); continue
        items = _retry(D.search_s1, area, f"{yr - 1}-06-01", f"{yr - 1}-08-31") or []
        dates = sorted({i.datetime.date() for i in items})
        if not dates:
            continue
        pick = [dates[int(j)] for j in np.linspace(0, len(dates) - 1, min(n_dates, len(dates)))]
        stack = []
        for d in pick:
            r = _retry(D.load_s1, area, [i for i in items if i.datetime.date() == d], with_angle=False)
            if r:
                stack += [v["hh_db"] for v in r.values()]
        if stack:
            out[yr] = np.nanmedian(np.stack(stack), 0).astype(np.float16)
            np.save(p, out[yr])
            log(f"  S1 winter {area} {yr}: {len(stack)} scenes")
    return out


def paired_dates(a_dates, b_dates, max_days=1):
    from datetime import date
    A = [date.fromisoformat(x) for x in a_dates]
    B = [date.fromisoformat(x) for x in b_dates]
    pairs = []
    for a in A:
        best = min(B, key=lambda b: abs((a - b).days)) if B else None
        if best is not None and abs((a - best).days) <= max_days:
            pairs.append((str(a), str(best)))
    return pairs
