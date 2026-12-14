# ruff: noqa: E501
"""Seed-0 joint stage trained on one training block only (Troy 2026-12-14, tropical-cyclone loss test).

The joint stage loses the atmosphere's tropical cyclones across its early training block (1994-2001) and keeps them in
the late one (2012-2021), switching on the CO2 input. Training on a single block tells whether that block's batches
remove the storms by themselves, with no second block to contrast against.

Each config is ufs1deg-era5-samudrace2-jointpairs-ftjoint-ufssst.yaml with the coupled and uncoupled-atmosphere
training data cut to one block, and the epoch count raised so the run takes about the same 2964 optimizer steps (the
learning-rate schedules are in steps and are unchanged). Inline inference runs every third epoch to keep the cost down.

    python make_block_configs.py
"""

import pathlib

import yaml

HERE = pathlib.Path(__file__).resolve().parent
BASE = "ufs1deg-era5-samudrace2-jointpairs-ftjoint-ufssst"
# block tag -> (index in the two-block concat, epochs for ~2964 batches)
BLOCKS = {"early": (0, 27), "late": (1, 22)}

for tag, (index, epochs) in BLOCKS.items():
    for suffix in ("", "-resume"):
        cfg = yaml.safe_load((HERE / f"{BASE}{suffix}.yaml").read_text())
        assert cfg["max_epochs"] == 12 and cfg["seed"] == 0
        coupled = cfg["train_loader"]["dataset"]["concat"]
        assert len(coupled) == 2
        cfg["train_loader"]["dataset"]["concat"] = [coupled[index]]
        years = coupled[index]["ocean"]["subset"]
        for source in cfg["train_loader_uncoupled_atmosphere"]["dataset"]["merge"]:
            assert len(source["concat"]) == 2
            assert source["concat"][index]["subset"] == years
            source["concat"] = [source["concat"][index]]
        cfg["max_epochs"] = epochs
        for inference in cfg["inference"]:
            inference["epochs"] = {"start": 2, "step": 3}
        name = f"{BASE}-{tag}block{suffix}"
        (HERE / f"{name}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        print("wrote", name, years, "epochs", epochs)
