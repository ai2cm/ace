# ruff: noqa: E501
"""ERA5 fine-tune of the CM4 ACE2.5 atmosphere (rs2) with ERA5 statistics and harmonized years (Troy 2026-12-18).

Base: ace2p5-rs2-era5-ft-cm4stats-2026-11-18.yaml, the config of the fine-tune behind the current pipeline
(Beaker results 01M7RB15DWN6N4GMFN37363CBQ; CM4 statistics, Jeremy's ERA5 split). Changes:
  years       training 1940-1979, 1994-2001, 2012-2021 (the ocean and coupled training years plus pre-1980);
              validation loss 2022-2023; 1980-1993 and 2002-2011 never trained on; 2024-2025 unused
  selection   inline inference over 1980-1993: 8 starts through 1980, 13 years each (18980 steps)
  statistics  mounted at /atmos_stats by the launcher: the statistics of Jeremy's 6-hourly ACE2.5-ERA5 paper model
              adapted by build_era5_stats.py (wind-stress sign, PRMSL in hPa, CM4 carbon_dioxide and lake_fraction)
  extra store read from weka, not from a Beaker dataset
  histograms  logged by the inline inference (log_histograms true)

    python make_config.py
"""

import copy
import pathlib

import yaml

HERE = pathlib.Path(__file__).resolve().parent
ERA5 = "2026-03-19-era5-1deg-8layer-1940-2025.zarr"
EXTRA = "2026-11-17-era5-1deg-ace2p5-extra-1940-2025.zarr"
TRAIN = [
    (None, "1979-12-31"),
    ("1994-01-01", "2001-12-31"),
    ("2012-01-01", "2021-12-31"),
]
VAL = ("2022-01-01", "2023-12-31")
N_YEARS = 13

cfg = yaml.safe_load((HERE / "ace2p5-rs2-era5-ft-cm4stats-2026-11-18.yaml").read_text())
prmsl = {"multiply_scalar": {"PRMSL": 0.01}}


def entry(pattern, start, stop, overwrite):
    out = {"data_path": "/climate-default", "file_pattern": pattern, "engine": "zarr"}
    if overwrite:
        out["overwrite"] = copy.deepcopy(prmsl)
    subset = {k: v for k, v in (("start_time", start), ("stop_time", stop)) if v}
    if subset:
        out["subset"] = subset
    return out


def merged(periods):
    if len(periods) == 1:
        ((a, b),) = periods
        return {"merge": [entry(ERA5, a, b, True), entry(EXTRA, a, b, False)]}
    return {
        "merge": [
            {"concat": [entry(ERA5, a, b, True) for a, b in periods]},
            {"concat": [entry(EXTRA, a, b, False) for a, b in periods]},
        ]
    }


old_train = cfg["train_loader"]["dataset"]
assert old_train["merge"][0]["concat"][0]["file_pattern"] == ERA5
assert old_train["merge"][0]["concat"][0]["overwrite"] == prmsl
cfg["train_loader"]["dataset"] = merged(TRAIN)
(val,) = cfg["validation"]
val["loader"]["dataset"] = merged([VAL])
(inf,) = cfg["inference"]
inf["n_forward_steps"] = N_YEARS * 1460
inf["loader"]["start_indices"]["times"] = [
    t.replace("1996-", "1980-") for t in inf["loader"]["start_indices"]["times"]
]
inf["loader"]["dataset"] = merged([(None, None)])
# Troy 2026-12-19: keep histograms (precipitation distribution) in every atmosphere training run. The run
# 01MA5DZ7Y3ZV135Q0F56SAPBRD was launched before this change, with log_histograms false.
inf["aggregator"]["log_histograms"] = True
(HERE / "ace2p5-rs2-era5-ft-era5stats.yaml").write_text(
    yaml.safe_dump(cfg, sort_keys=False)
)
print("wrote", inf["loader"]["start_indices"]["times"], inf["n_forward_steps"])
