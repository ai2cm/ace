# ruff: noqa: E501, E401, E702
"""ERA5 normalization statistics for the CM4-pretrained ACE2.5 atmosphere (2026-12-18).

Base: andrep/2026-03-19-era5-1deg-8layer-stats-1990-2019, the set of Jeremy's 6-hourly ACE2.5-ERA5 paper model.
Adapted to the variable conventions this network reads from ERA5:
  eastward/northward_surface_wind_stress = -ERA5 eastward/northward_surface_stress (mean sign flipped, spread kept)
  PRMSL in hPa (x0.01)
  carbon_dioxide (ppm) and lake_fraction: CM4 values (01KXNT0RA6VX2YTZ8WJ936Q5RS coupled_atmosphere); the CO2
  response was learned on 1x-4x CO2 and ERA5's 17 ppm spread would put 550 ppm ten standard deviations out.
usage: python build.py <jeremy stats dir> <cm4 stats dir> <out dir> <config with in_names/out_names>
"""

import sys

import xarray as xr
import yaml

j, c, out, cfg = sys.argv[1:]
step = yaml.safe_load(open(cfg))["stepper"]["step"]["config"]
names = list(dict.fromkeys(step["in_names"] + step["out_names"]))
for f in ("centering", "scaling-full-field", "scaling-residual"):
    J = xr.open_dataset(f"{j}/{f}.nc").load()
    C = xr.open_dataset(f"{c}/{f}.nc").load()
    sign = -1.0 if f == "centering" else 1.0
    for d in ("eastward", "northward"):
        J[f"{d}_surface_wind_stress"] = sign * J[f"{d}_surface_stress"]
    J["PRMSL"] = J["PRMSL"] * 0.01
    for n in ("carbon_dioxide", "lake_fraction"):
        J[n] = C[n].astype(J["PRESsfc"].dtype)
    missing = [n for n in names if n not in J]
    assert not missing, missing
    J.attrs["history"] = (
        J.attrs.get("history", "")
        + " | adapted by ufs1980s/era5_stats_for_cm4_atmosphere/build.py: wind stress sign, PRMSL hPa, CM4 carbon_dioxide and lake_fraction"
    )
    J.to_netcdf(f"{out}/{f}.nc")
    print(
        f,
        {
            n: float(J[n])
            for n in (
                "PRMSL",
                "carbon_dioxide",
                "lake_fraction",
                "eastward_surface_wind_stress",
                "specific_total_water_0",
            )
        },
    )
