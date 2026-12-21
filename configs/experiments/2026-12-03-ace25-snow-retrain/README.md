# ACE2.5 snow round: CM4 scenario arms on a re-split 1pctCO2, and ERA5

This round retrains the control and masked-naive snow arms with the ACE2.5 architecture and loss
(arXiv 2611.28315: `NoiseConditionedSFNO` with `embed_dim: 512`, `noise_embed_dim: 32`,
`spectral_ratio: 0.125`, `filter_num_groups: 16`, `normalize_big_skip: true`; loss weight
`h500: 5.0`). It keeps this project's fine-tuning recipe (random 1-5 forward steps, last step
only) and the energy corrector. Both stages are shorter than in `2026-11-23-ace2s-snow-randco2-retrain`:
there, inline climate and snow error stopped improving by stage-1 epochs 10-15 while validation
loss kept falling, and long fine-tunes drifted inline.

## CM4: piControl + 1pctCO2 + random CO2

The 1pctCO2 split moves the test period to the warm end of the ramp:

| years | role |
|---|---|
| 0001-0005 | validation (`val_1pct_early`) |
| 0006-0085 | training |
| 0086-0090 | validation (`val_1pct_late`) |
| 0091-0130 | test |
| 0131-0140 | final holdout, never read |

The piControl (train 0156-0235, validation 0236-0240, tail 0311-0351 held out) and random-CO2
(ic_0001 and ic_0002 train, ic_0003 year 0155 validates) splits are unchanged. The
`inference_1pct` rollouts start 0001-01-02, 0002-0004 and 0081-0084, so every one ends before 0090.
Both arms normalize with stats pooled over the new training windows,
`2026-12-03-cm4-pic-1pct-randco2-daily-land-snow-masked-stats` (`01M8XSXT34C44DX3PPBZQ9XEV1`),
so the variables they share cannot have different stats. It holds the `_masked` entries, which
the control arm does not read; its other entries are identical to
`2026-12-03-cm4-pic-1pct-randco2-daily-stats`. Both datasets were built from
`2026-06-19-CM4-1pctCO2-atmosphere-land-1deg-8layer-140yr-daily-stats-0006-0086` (branch
`scripts/cm4-scenario-1deg-daily-datasets`) and `run_scenario_pipeline.sh` (branch
`scripts/snow-masked-channels-per-land-area`).

| arm | stage-1 seeds | fine-tunes |
|---|---|---|
| masked-naive | rs0-rs3, 15 epochs; rs0 runs to 45 (`-45ep` config) | 2 per seed from `ema_ckpt_0015.tar`, plus 2 from rs0's `ema_ckpt_0045.tar` |
| control | rs0, rs1, 15 epochs | 1 per seed from `ema_ckpt_0015.tar` |

Stage 1 saves an EMA checkpoint every 5 epochs and fine-tunes save one every epoch, for 20 epochs.
The rs0 run is the length check: its epoch-15 checkpoint is that seed's stage-1 model, and its
epoch-45 fine-tunes are compared with its epoch-15 ones against the fine-tune seed spread.

**Checkpoint choice.** Each fine-tune is screened at epochs 5, 10, 15 and 20 on the trained ramp,
0001-01-02 to 0090-11-13, with 8 ensemble members and without field writes (`screen`). A member
drifts if, in any calendar decade (0001-0010 to 0081-0090), its global-mean `TMP2m` of the `annual`
diagnostics differs from CM4's by more than 0.2 K or, in the masked-naive arm, its mean masked
snow amount over the `north_of_40S` box of the `snow_season` diagnostics differs from CM4's by more
than 2 kg/m² (either sign); an epoch is stable only if no member drifts. The 0.2 K
threshold separates the 2026-11-23 round's drifting runs from the rest; global means do not show
that round's snow excursions, so the `TMP2m` check covers climate drift and the snow check snow
drift. Among the stable screened epochs, the one with the lowest screen
`time_mean_norm/rmse/channel_mean` is selected (the 5-year inline errors barely vary across
fine-tune epochs); if none is stable, epoch 20 is taken and the run counts as unstable. The test
period never enters the choice. The selected checkpoint then runs `1pctco2` (to 0130-11-13),
`test-restart` (0091-01-01 to 0130-11-12), `picontrol` and `randco2-{1x,2x,4x}co2`.

## ERA5

Same data, split and stats as `2026-09-17-ace2s-snow-inline-metrics-train` (training 1940-1995,
2011-2019 and 2021-2025, about 25,500 samples per epoch). Stage 1 runs 40 epochs with an EMA
checkpoint every 10; fine-tunes run 10 epochs from `ema_ckpt_0040.tar`, saving every epoch. Runs:
masked-naive rs0 and rs1, control rs0, one fine-tune each. Fine-tune epoch 10 is evaluated on the
2026-09-25 holdout set (8 x 5 years, `holdout`), and the masked-naive runs also with the snow
gain cap of `2026-12-02-era5-snow-gain-cap` (`holdout-gain-cap`).

## CM4: ACE2S architecture on this round's schedule (added 2026-12-09)

The masked-naive models above came out 10-22% worse than the 2026-11-23 ACE2S models in piControl
time-mean pattern error, and almost all of the 3x saving per model came from the shorter schedule,
not the architecture. The `cm4-masked-naive-ace2s-arch` arm separates the two: the masked-naive
configs with the 2026-11-23 architecture and loss (`embed_dim: 384`, `noise_embed_dim: 64`, no
`normalize_big_skip`, `filter_num_groups` or `spectral_ratio`, so their defaults; no `h500` loss
weight), and everything else unchanged. The fine-tune config reads the architecture from its
stage-1 checkpoint, so there only the loss weight differs. The model code is newer than in the
2026-11-23 round. As far as the diff shows, the changes are refactors that leave the network
unchanged at these settings: weight layout, non-reentrant checkpointing, dropped deprecated keys.

Stage-1 seeds rs0 (45 epochs, the length check), rs1 and rs2; fine-tunes `rs0-ep15-ft0`,
`rs0-ep45-ft0`, `rs1-ep15-ft0` and `rs2-ep15-ft0`. Screens, checkpoint choice and evaluations are
those of the masked-naive arm, with its evaluator configs.

The three `ep15` fine-tunes went unstable in their inline rollouts by fine-tune epoch 2-4, while
`rs0-ep45-ft0` stayed stable for all 20 epochs, so this arm needs the 45-epoch stage 1. Seeds rs1
and rs2 are continued from epoch 15 to 45 (`run-ace-train-resume.sh`, with
`cm4-masked-naive-ace2s-arch-1-step-pretrain-daily-45ep-resume.yaml`): the finished run's
`ckpt.tar` (weights, EMA and optimizer state; the learning rate is constant) is restored and
training continues in the same W&B run. Each is then fine-tuned from `ema_ckpt_0045.tar`
(`rs1-ep45-ft0`, `rs2-ep45-ft0`), screened and evaluated like `rs0-ep45-ft0`. The three `ep45`
models against the 2026-11-23 ACE2S models measure the effect of this round's split (with its
stats and checkpoint choice) at a fixed architecture.

## Launching

All scripts run from this directory; W&B group `ace25-snow-retrain`, outputs under
`gs://vcm-ml-intermediate/2026-12-03-ace25-snow-retrain/`. `DRY_RUN=1` prints the gantry commands.

1. `./run-dry-run.sh stage1`, then `./run-dry-run.sh finetune cm4 <dataset>` and
   `./run-dry-run.sh screen <dataset>` from the dry-run results.
2. `./run-ace-train.sh [run ...]`: the nine stage-1 runs, named `<arm>-rs<seed>`.
   `./run-ace-train-resume.sh <arm>-rs<seed> <stage-1 dataset> ...` continues a finished 15-epoch
   run to epoch 45 (`./run-dry-run.sh resume <arm>-rs<seed> <dataset>` first).
3. `./run-ace-finetune.sh <arm>-rs<seed>-ep<epoch>-ft<seed> <stage-1 dataset> ...`.
4. `bash -c 'source ./run-ace-evaluator.sh; <function> <run> <dataset> ...'`, with
   `screen_checkpoints`, `evaluate_selected` or `evaluate_era5` (see the script's header).

## Runs

Result datasets are each experiment's last job's; preempted jobs resumed from their own checkpoints
as new jobs in the same experiment. Each fine-tune starts from its stage-1 run's result dataset
(for the ACE2S-architecture `rs1-ep45` and `rs2-ep45` ones, that of the run continuing to epoch 45),
except the `cm4-masked-naive-rs0-ep15` ones, which start from `01M9029B9HZQ6NYZF56WXGWDCC`, a copy
of that run's `ema_ckpt_0015.tar` made while it continued to epoch 45, and
`cm4-masked-naive-ace2s-arch-rs0-ep15-ft0`, which starts from `01M9HY9F7EMWQW76PC1JC7ARXQ`, the
same kind of copy.

| run | Beaker experiment | result dataset |
|---|---|---|
| `cm4-masked-naive-rs0` (45 epochs) | `01M8YH2K35MKE5P9GZ0WGGC668` | `01M92GHNH4DHX7T5SFNSWWZQJC` |
| `cm4-masked-naive-rs1` | `01M8YH2S66Y0KQCPH50H0NBTMX` | `01M8YH2S6AA4MSEEMMDQ8SEW3G` |
| `cm4-masked-naive-rs2` | `01M8YH30027QQKPX5N1HWXJTQ0` | `01M8YH300BZKWWJC513CA8A8K7` |
| `cm4-masked-naive-rs3` | `01M8YH36VKV8T51KYAK5PEE5AX` | `01M8YH36VXXKQ55YP6WP45KKR6` |
| `cm4-control-rs0` | `01M8YH3D7NZ9P85CJZ9GZ3S623` | `01M8YH3D7Z1M7H14Z67GZANJVD` |
| `cm4-control-rs1` | `01M8YH3KG6XE70V6KEBCBY9573` | `01M8YH3KGCP2F9AB9FAE3GVN4N` |
| `era5-masked-naive-rs0` | `01M8YH3SQTQ33D8EMPNQ4DX10D` | `01M8YH3SR6C3GFGVE663QBBNDA` |
| `era5-masked-naive-rs1` | `01M8YH408NQ9Y9BGGT000FMTYS` | `01M8YH408WVA4T4G764YB10M0N` |
| `era5-control-rs0` | `01M8YH46WA80PBV9G95DHNWFW5` | `01M8YH46WJPS1W7QFVRMGG6ZDK` |
| `cm4-masked-naive-rs0-ep15-ft0` | `01M902AAFQFV3C04ZVHE2Y15J1` | `01M92GRCB21S7PTGGHW8QS73WN` |
| `cm4-masked-naive-rs0-ep15-ft1` | `01M91J4B7GR44T8JRMQ52P41ZF` | `01M94KW1ZSYX8SXSX2Q2BS35G5` |
| `cm4-masked-naive-rs0-ep45-ft0` | `01M93KBP5EY40XA9PPFQSHMXTR` | `01M95FJ2QT00FMZWRNQ61R1CWJ` |
| `cm4-masked-naive-rs0-ep45-ft1` | `01M93KBXWR5H9Q85QF2W2QB7BJ` | `01M95FKXDXTYQ99T7MZEH5PFZN` |
| `cm4-masked-naive-rs1-ep15-ft0` | `01M90066D1VP36FDGQNJ7HXTQM` | `01M91RKCW1ENJ24RJYS504X8HD` |
| `cm4-masked-naive-rs1-ep15-ft1` | `01M91J4G6NFZQCQB6SJ5EMBMNZ` | `01M9567K5E5ET32DGEVE5MGCE5` |
| `cm4-masked-naive-rs2-ep15-ft0` | `01M901Z9FG4PX5SP8WKKVSB206` | `01M91E47BPW0ST1RRVRF0WYCJW` |
| `cm4-masked-naive-rs2-ep15-ft1` | `01M91J4N6E9D52XSHSZG0JV41V` | `01M9567WT3SS0S3DC7SN1Y7GXY` |
| `cm4-masked-naive-rs3-ep15-ft0` | `01M900SFSD21KHB8D0MGWGEF9F` | `01M900SFSPJMFPM7QNZ88VPS11` |
| `cm4-masked-naive-rs3-ep15-ft1` | `01M91J4T79763PN83134VZ1D01` | `01M94PVKCXAFRNXJJNFGRTC8KX` |
| `cm4-control-rs0-ep15-ft0` | `01M8ZZVSHYDZ1SP8WGK5SPCJE2` | `01M91ZF29AVZTPJG5APAMFVP8W` |
| `cm4-control-rs1-ep15-ft0` | `01M900SPKTXHV2DDNGTJT89EJG` | `01M900SPM6CDTPDFYKQQANJB36` |
| `era5-masked-naive-rs0-ep40-ft0` | `01M905GHKAG4DZHAQY84RMKAFF` | `01M905GHKHD9M6KX2SN7M6ARJM` |
| `era5-masked-naive-rs1-ep40-ft0` | `01M9056T2982GDAJ6CRPJJ4PSY` | `01M9056T2EPJGJBEDFRC24RCKA` |
| `era5-control-rs0-ep40-ft0` | `01M91J4ZG6WP1Z5DJTQJ8PPPQA` | `01M91J4ZGCBHTF4ZMQ09T9NZ50` |
| `cm4-masked-naive-ace2s-arch-rs0` (45 epochs) | `01M9FEX7PY3VDAJN4NA506N8EC` | `01M9FEX7QE83ZWPVFGQJ6W3AA8` |
| `cm4-masked-naive-ace2s-arch-rs1` | `01M9FEXDX51Y71K9PYG236NPK0` | `01M9FEXDXE4C5ABXQ9F6ZQF8GN` |
| `cm4-masked-naive-ace2s-arch-rs1`, epochs 16-45 | `01M9VG8YBW815SRAK21MW4706Q` | `01M9YP7PAP513C7WKJZRD7Z7ZC` |
| `cm4-masked-naive-ace2s-arch-rs2` | `01M9FEXM5JQZ60PKN48TQK8EEQ` | `01M9FEXM5ZZ1PE9B0XABEBD7WW` |
| `cm4-masked-naive-ace2s-arch-rs2`, epochs 16-45 | `01M9VG95F50X4Z5NBJ6YA23VS9` | `01M9VG95FA8JM8426ZYABPNJCQ` |
| `cm4-masked-naive-ace2s-arch-rs0-ep15-ft0` | `01M9HYJHC989MB2TY5XS881KA0` | `01M9HYJHD44VK55ATN31FPN939` |
| `cm4-masked-naive-ace2s-arch-rs1-ep15-ft0` | `01M9H9P35MDVHCK1GJWSXCY9N1` | `01M9H9P35VT2DJMYB5WE4ZMM5N` |
| `cm4-masked-naive-ace2s-arch-rs2-ep15-ft0` | `01M9H9PBYEGWTN7HYXBW40H09J` | `01M9PWXBCFFVXC413M68MET40F` |
| `cm4-masked-naive-ace2s-arch-rs0-ep45-ft0` | `01M9Q3HAX5QD209Z30VP354W7S` | `01M9Q3HAXQA2QYXX7H6BX2NGN2` |
| `cm4-masked-naive-ace2s-arch-rs1-ep45-ft0` | `01M9ZCA9RA4VG2T02F0206AWGQ` | `01MA2HE5AY2K0VEPY2VG7CB911` |
| `cm4-masked-naive-ace2s-arch-rs2-ep45-ft0` | `01M9YV41YV7125EWAKF2EGK23Q` | `01M9YV41Z5VN6Q9974CJBKA53J` |

## Selected checkpoints

Each CM4 fine-tune's evaluated checkpoint is `training_checkpoints/ema_ckpt_<epoch>.tar` in its
result dataset, chosen by the rule under **Checkpoint choice**, for the ACE2.5 fine-tunes from 48
screens. Screen error is `time_mean_norm/rmse/channel_mean` over 0001-0090. Every ACE2.5 fine-tune
had at least one stable epoch; the three unstable screens were all from stage-1 seed rs2 (ft0 epoch
20, ft1 epochs 15 and 20). The ERA5 fine-tunes are evaluated at epoch 10, fixed in advance.

| fine-tune | stable epochs | selected epoch | screen error |
|---|---|---|---|
| `cm4-masked-naive-rs0-ep15-ft0` | 5, 10, 15, 20 | 15 | 0.0202 |
| `cm4-masked-naive-rs0-ep15-ft1` | 5, 10, 15, 20 | 15 | 0.0178 |
| `cm4-masked-naive-rs0-ep45-ft0` | 5, 10, 15, 20 | 20 | 0.0146 |
| `cm4-masked-naive-rs0-ep45-ft1` | 5, 10, 15, 20 | 10 | 0.0210 |
| `cm4-masked-naive-rs1-ep15-ft0` | 5, 10, 15, 20 | 5 | 0.0153 |
| `cm4-masked-naive-rs1-ep15-ft1` | 5, 10, 15, 20 | 5 | 0.0141 |
| `cm4-masked-naive-rs2-ep15-ft0` | 5, 10, 15 | 5 | 0.0162 |
| `cm4-masked-naive-rs2-ep15-ft1` | 5, 10 | 5 | 0.0167 |
| `cm4-masked-naive-rs3-ep15-ft0` | 5, 10, 15, 20 | 10 | 0.0157 |
| `cm4-masked-naive-rs3-ep15-ft1` | 5, 10, 15, 20 | 5 | 0.0207 |
| `cm4-control-rs0-ep15-ft0` | 5, 10, 15, 20 | 20 | 0.0136 |
| `cm4-control-rs1-ep15-ft0` | 5, 10, 15, 20 | 10 | 0.0183 |
| `cm4-masked-naive-ace2s-arch-rs0-ep45-ft0` | 5, 10, 15, 20 | 15 | 0.0169 |
| `cm4-masked-naive-ace2s-arch-rs1-ep45-ft0` | 5, 10, 15, 20 | 15 | 0.0267 |
| `cm4-masked-naive-ace2s-arch-rs2-ep45-ft0` | 3, 4, 5 | 4 | 0.0190 |

The ACE2S-architecture rows come from their own screens at fine-tune epochs 5, 10, 15 and 20, by
the same rule. `rs2-ep45-ft0` broke at fine-tune epoch 5: its screen there passes the drift limits
but has 3.9 times epoch 4's screen error, and from epoch 10 all 8 members drift. Its epochs 3 and 4
were screened as well, and epoch 4 is evaluated. The `ep15` fine-tunes broke in their inline
rollouts by fine-tune epoch 2-4 and are not evaluated.
