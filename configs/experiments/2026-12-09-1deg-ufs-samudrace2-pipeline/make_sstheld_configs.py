# ruff: noqa: E501
"""Coupled stages on the held-SST atmosphere (atmosphere/ace2p5-rs2-era5-ft-era5stats-sstheld.yaml), Troy 2026-12-24.

That atmosphere is the ERA5-statistics fine-tune retrained with ERA5 bulk SST held over 5-day blocks as its open-water
surface_temperature. Its own run over the replay SST gives a different heat-content corrector constant
(amip_constant.py, training years 1994-2001 + 2012-2021), so the two paper-recipe stages are written with that
constant and nothing else changed:
  fto-era5stats-sstheld            ufs1deg-era5-samudrace2-fto-era5stats.yaml (ocean trained, atmosphere frozen)
  fto-then-alt-era5stats-sstheld   ufs1deg-era5-samudrace2-fto-then-alt-era5stats.yaml (alternating stage 2, seed 0)
The launchers must mount the held-SST atmosphere (ATMOS_DS) and the ERA5 statistics (ATMOS_STATS_DS).

    python make_sstheld_configs.py <constant_unaccounted_heating in W/m2>
"""

import pathlib
import sys

import yaml

HERE = pathlib.Path(__file__).resolve().parent
uh = round(float(sys.argv[1]), 2)
assert -6.0 < uh < 0.0, uh
PREFIX = "ufs1deg-era5-samudrace2-"


def set_constant(node):
    n = 0
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "constant_unaccounted_heating":
                node[key] = uh
                n += 1
            else:
                n += set_constant(value)
    elif isinstance(node, list):
        n += sum(set_constant(value) for value in node)
    return n


for stage in ("fto-era5stats", "fto-then-alt-era5stats"):
    for suffix in ("", "-resume"):
        cfg = yaml.safe_load((HERE / f"{PREFIX}{stage}{suffix}.yaml").read_text())
        assert set_constant(cfg) == 1
        (HERE / f"{PREFIX}{stage}-sstheld{suffix}.yaml").write_text(
            yaml.safe_dump(cfg, sort_keys=False)
        )
print("wrote 4 configs with constant", uh)
