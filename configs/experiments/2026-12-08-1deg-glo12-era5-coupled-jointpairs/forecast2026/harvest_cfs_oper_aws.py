# ruff: noqa
# mypy: ignore-errors
"""CFSv2 operational monthly means from the AWS archive (noaa-cfs-pds) for init days NCEI lacks. Same rows as the NCEI
harvest: initYYYYMM,initYYYYMMDD,diurnal-hour,verifYYYYMM,Nino3.4 box TMP:surface (K).   python harvest_cfs_oper_aws.py
"""

import concurrent.futures as cf
import os
import re
import sys
import tempfile
import urllib.request

import numpy as np
import xarray as xr

B = "https://noaa-cfs-pds.s3.amazonaws.com"
OUT = "/home/troya/operational-ic/cfsv2/cfsv2_operational_2026_aws.csv"
DAYS = sys.argv[1:] or [
    "20251229",
    "20251230",
    "20251231",
    "20260129",
    "20260130",
    "20260131",
    "20260226",
    "20260227",
    "20260228",
]


def http(url, rng=None, tries=4):
    for t in range(tries):
        try:
            req = urllib.request.Request(url)
            if rng:
                req.add_header("Range", f"bytes={rng[0]}-{rng[1]}")
            with urllib.request.urlopen(req, timeout=90) as r:
                return r.read()
        except Exception:
            if t == tries - 1:
                raise


def keys_for(day):
    out = []
    for hh in ("00", "06", "12", "18"):
        token = None
        while True:
            u = f"{B}/?list-type=2&prefix=cfs.{day}/{hh}/monthly_grib_01/flxf"
            if token:
                import urllib.parse

                u += "&continuation-token=" + urllib.parse.quote(token)
            xml = http(u).decode()
            out += re.findall(r"<Key>([^<]+\.grb2)</Key>", xml)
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
    inv = http(f"{B}/{key}.idx").decode().strip().split("\n")
    for i, ln in enumerate(inv):
        p = ln.split(":")
        if len(p) > 4 and p[3] == "TMP" and p[4] == "surface":
            start = int(p[1])
            end = int(inv[i + 1].split(":")[1]) - 1
            return f"{init[:6]},{init[:8]},{cyc},{verif},{box(http(f'{B}/{key}', rng=(start, end))):.4f}"


def safe(k):
    try:
        return record(k)
    except Exception:
        return None


keys = [k for d in DAYS for k in keys_for(d)]
print(len(keys), "files", flush=True)
n = 0
with open(OUT, "w") as fh, cf.ThreadPoolExecutor(16) as ex:
    for row in ex.map(safe, keys):
        if row:
            fh.write(row + "\n")
            n += 1
print(f"done: {n} records -> {OUT}")
