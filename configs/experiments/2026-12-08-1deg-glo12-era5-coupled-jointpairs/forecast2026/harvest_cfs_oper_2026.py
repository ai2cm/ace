# ruff: noqa
# mypy: ignore-errors
"""CFSv2 OPERATIONAL monthly means for 2025 (the reforecast stops at 2011).

Same lagged-ensemble construction as the reforecast harvest: last three
initialization days of the month before each nominal month, four cycles each.
Filenames differ: flxf.NN.{initYYYYMMDDHH}.{verifYYYYMM}.avrg.grib.CCZ.grb2
"""

import concurrent.futures as cf
import os
import re
import tempfile
import urllib.request

import numpy as np
import xarray as xr

EP = "https://www.ncei.noaa.gov/oa/prod-cfs-operational-forecast"
PFX = "monthly-means"
OUT = "/home/troya/operational-ic/cfsv2/cfsv2_operational_2026.csv"
NOMINAL = [(2026, m) for m in range(1, 13)]


def http(url, rng=None, tries=3):
    for t in range(tries):
        try:
            req = urllib.request.Request(url)
            if rng:
                req.add_header("Range", f"bytes={rng[0]}-{rng[1]}")
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except Exception:
            if t == tries - 1:
                raise
    return None


def ls(prefix):
    with urllib.request.urlopen(
        f"{EP}?list-type=2&delimiter=/&prefix={prefix}", timeout=60
    ) as r:
        return [
            p
            for p in re.findall(r"<Prefix>([^<]+)</Prefix>", r.read().decode())
            if p != prefix
        ]


def keys_for(ym, day):
    out, token = [], None
    while True:
        u = f"{EP}?list-type=2&prefix={PFX}/{ym[:4]}/{ym}/{day}/"
        if token:
            import urllib.parse

            u += "&continuation-token=" + urllib.parse.quote(token)
        xml = http(u).decode()
        out += [k for k in re.findall(r"<Key>([^<]+\.grb2)</Key>", xml)]
        m = re.search(r"<NextContinuationToken>([^<]+)<", xml)
        if not m:
            break
        token = m.group(1)
    return out


def box(gb):
    with tempfile.NamedTemporaryFile(suffix=".grb2", delete=False) as f:
        f.write(gb)
        path = f.name
    try:
        ds = xr.open_dataset(path, engine="cfgrib", backend_kwargs={"indexpath": ""})
        da = ds[list(ds.data_vars)[0]]
        la, lo = np.meshgrid(da.latitude.values, da.longitude.values, indexing="ij")
        w = np.cos(np.deg2rad(la)) * (
            (la >= -5) & (la <= 5) & (lo >= 190) & (lo <= 240)
        )
        v = float((da.values * w).sum() / w.sum())
        ds.close()
        return v
    finally:
        os.unlink(path)


def record(key):
    m = re.search(r"flxf\.\d+\.(\d{10})\.(\d{6})\.avrg\.grib\.(\d{2})Z", key)
    if not m:
        return None
    init, verif, cyc = m.groups()
    inv = http(f"{EP}/{key}.inv").decode().strip().split("\n")
    start = end = None
    for i, ln in enumerate(inv):
        p = ln.split(":")
        if len(p) > 4 and p[3] == "TMP" and p[4] == "surface":
            start = int(p[1])
            end = (
                int(inv[i + 1].split(":")[1]) - 1
                if i + 1 < len(inv)
                else start + 3_000_000
            )
            break
    if start is None:
        return None
    return f"{init[:6]},{init[:8]},{cyc},{verif},{box(http(f'{EP}/{key}', rng=(start, end))):.4f}"


def _safe(k):
    try:
        return record(k)
    except Exception:
        return None


todo = []
for y, m in NOMINAL:
    py, pm = (y, m - 1) if m > 1 else (y - 1, 12)
    ym = f"{py}{pm:02d}"
    days = sorted(p.rstrip("/").split("/")[-1] for p in ls(f"{PFX}/{py}/{ym}/"))[-3:]
    todo += [(ym, d) for d in days]
print(f"{len(todo)} initialization days", flush=True)
keys = []
with cf.ThreadPoolExecutor(12) as ex:
    for ks in ex.map(lambda t: keys_for(*t), todo):
        keys += ks
print(f"{len(keys)} member files", flush=True)
n = 0
with open(OUT, "w") as fh, cf.ThreadPoolExecutor(16) as ex:
    for row in ex.map(_safe, keys):
        if row:
            fh.write(row + "\n")
            n += 1
            if n % 400 == 0:
                print(f"  {n}", flush=True)
print(f"done: {n} records -> {OUT}")
