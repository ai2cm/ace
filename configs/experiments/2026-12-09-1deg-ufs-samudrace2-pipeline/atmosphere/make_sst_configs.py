# ruff: noqa: E501
"""Two ERA5 fine-tunes that change how the atmosphere sees the sea surface (Troy 2026-12-23).

Base: ace2p5-rs2-era5-ft-era5stats.yaml (ERA5 skin temperature prescribed over open water every 6 hours). In coupled
stepping the atmosphere instead gets the ocean's bulk SST, held over each 5-day ocean step. Both variants read the
store of build_era5_sst_forcing.py (ERA5 bulk SST held over 5-day blocks) and change nothing else: same starting
weights, years, statistics, loss, learning rate, epochs and 1980-1993 selection runs.

  sstheld     "train ACE as it is coupled": surface_temperature comes from the new store (open-water part = held bulk
              SST), so the fine-tune prescribes what the coupler prescribes. The store goes first in each merge.
  sstchannel  "SST as its own channel": bulk_sea_surface_temperature is a new channel, prescribed over open water
              through the usual ocean block (so the coupler can write the ocean's SST onto it with no code change);
              surface_temperature (ERA5 skin temperature) is predicted in every cell. The new channel is last in
              in_names and out_names, so the pretrained weights fill the initial slice of the first and last layers.
              Statistics: the base set plus the new channel (build_sst_channel_stats.py), mounted by the launcher.

    python make_sst_configs.py
"""

import copy
import pathlib

import yaml

HERE = pathlib.Path(__file__).resolve().parent
STORE = "2026-12-23-era5-1deg-6h-sst-held-5day-1940-2025.zarr"
ERA5 = "2026-03-19-era5-1deg-8layer-1940-2025.zarr"
NEW = "bulk_sea_surface_temperature"
base = yaml.safe_load((HERE / "ace2p5-rs2-era5-ft-era5stats.yaml").read_text())


def add_store(dataset, first):
    """Add the held-SST store to a merge, with the subsets of the ERA5 member."""
    members = dataset["merge"]
    era = members[0]

    def twin(m):
        assert m["file_pattern"] == ERA5
        out = {"data_path": "/climate-default", "file_pattern": STORE, "engine": "zarr"}
        if "subset" in m:
            out["subset"] = copy.deepcopy(m["subset"])
        return out

    new = {"concat": [twin(m) for m in era["concat"]]} if "concat" in era else twin(era)
    dataset["merge"] = [new] + members if first else members + [new]


def datasets(cfg):
    yield cfg["train_loader"]["dataset"]
    for v in cfg["validation"]:
        yield v["loader"]["dataset"]
    for i in cfg["inference"]:
        yield i["loader"]["dataset"]


held = copy.deepcopy(base)
for d in datasets(held):
    add_store(d, first=True)
(HERE / "ace2p5-rs2-era5-ft-era5stats-sstheld.yaml").write_text(
    yaml.safe_dump(held, sort_keys=False)
)

chan = copy.deepcopy(base)
for d in datasets(chan):
    add_store(d, first=False)
step = chan["stepper"]["step"]["config"]
assert step["ocean"] == {
    "surface_temperature_name": "surface_temperature",
    "ocean_fraction_name": "ocean_fraction",
    "interpolate": True,
}
step["ocean"]["surface_temperature_name"] = NEW
step["in_names"].append(NEW)
step["out_names"].append(NEW)
(HERE / "ace2p5-rs2-era5-ft-era5stats-sstchannel.yaml").write_text(
    yaml.safe_dump(chan, sort_keys=False)
)
print("wrote sstheld and sstchannel")
