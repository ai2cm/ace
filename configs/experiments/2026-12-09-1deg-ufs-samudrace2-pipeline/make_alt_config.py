# ruff: noqa: E501
"""1deg UFS + ERA5 alternating stage 2 for the SamudrACE2 weights: a control for the tropical-cyclone loss (Troy 2026-12-14).

Every joint-pairs stage 2 on the SamudrACE2 atmosphere loses its 1981-2008 tropical cyclones; the one alternating
stage 2 that kept them used the earlier atmosphere weights
(../2026-11-19-1deg-ufs-era5-coupled-jointpairs/base-two-stage-alternating.yaml). This config is the seed-0 joint
stage (ufs1deg-era5-samudrace2-jointpairs-ftjoint-ufssst.yaml: SamudrACE2 components, same data, same FTO ocean at
/ocean_ckpt.tar, same constant unaccounted heating) with only the epoch count, optimization block and
stepper_training block of that alternating recipe, and without the uncoupled-atmosphere loader.

    python make_alt_config.py [training seed, default 0]

Seeds 1-3 (Troy 2026-12-15) repeat the alternating stage from the same FTO ocean with only the training seed changed.
"""

import copy
import pathlib
import sys

import yaml

HERE = pathlib.Path(__file__).resolve().parent
BASE = HERE / "ufs1deg-era5-samudrace2-jointpairs-ftjoint-ufssst.yaml"
RECIPE = (
    HERE.parent
    / "2026-11-19-1deg-ufs-era5-coupled-jointpairs/base-two-stage-alternating.yaml"
)
NAME = "ufs1deg-era5-samudrace2-fto-then-alt"
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
if seed:
    NAME = f"{NAME}-seed{seed}"
SWAPPED = ("max_epochs", "optimization", "stepper_training")

for suffix in ("", "-resume"):
    cfg = yaml.safe_load(BASE.with_name(BASE.stem + suffix + ".yaml").read_text())
    recipe = yaml.safe_load(RECIPE.read_text())
    for key in SWAPPED:
        cfg[key] = copy.deepcopy(recipe[key])
    del cfg["train_loader_uncoupled_atmosphere"]
    assert cfg["seed"] == 0
    cfg["seed"] = seed
    (HERE / f"{NAME}{suffix}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print("wrote", NAME + suffix, "epochs", cfg["max_epochs"])
