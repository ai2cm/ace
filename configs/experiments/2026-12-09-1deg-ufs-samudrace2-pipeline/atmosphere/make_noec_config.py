# ruff: noqa: E501
"""Twin of the ERA5-statistics atmosphere fine-tune without the atmosphere energy corrector (Troy 2026-12-30).

Base: ace2p5-rs2-era5-ft-era5stats.yaml (make_config.py; results 01MA5DZ7Y91Y5J7VKE4QTMMVPX). One change:
  corrector.total_energy_budget_correction  {method: constant_temperature} -> null
The dry-air and moisture corrections, years, statistics, start checkpoint, schedule and seed are unchanged.

    python make_noec_config.py
"""

import pathlib

import yaml

HERE = pathlib.Path(__file__).resolve().parent
cfg = yaml.safe_load((HERE / "ace2p5-rs2-era5-ft-era5stats.yaml").read_text())
corrector = cfg["stepper"]["step"]["config"]["corrector"]
assert corrector["total_energy_budget_correction"] == {"method": "constant_temperature"}
corrector["total_energy_budget_correction"] = None
(HERE / "ace2p5-rs2-era5-ft-era5stats-noec.yaml").write_text(
    yaml.safe_dump(cfg, sort_keys=False)
)
print("wrote ace2p5-rs2-era5-ft-era5stats-noec.yaml")
