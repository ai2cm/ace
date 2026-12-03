"""Tests for the W&B sample-media patch in ``fastgen_train``.

These drive FastGen's real ``WandbCallback._save_batch`` / ``_log_panels``
(which write PNGs via ``save_media`` and wrap them in ``wandb.Image``) with
only the W&B run and ``wandb.log`` stubbed out.
"""

from __future__ import annotations

import pathlib

import numpy as np
import pytest
import torch
from PIL import Image

pytest.importorskip("fastgen.callbacks.wandb")

import fastgen.callbacks.wandb as wandb_cb  # noqa: E402
from fastgen.callbacks.wandb import WandbCallback  # noqa: E402

from fme.downscaling.distillation.fastgen_train import (  # noqa: E402
    _ACE_ORIG_SAVE_BATCH_ATTR,
    _install_wandb_media_patch,
)


@pytest.fixture(autouse=True)
def _restore_save_batch():
    """Undo the class-level patch after each test."""
    original = WandbCallback.__dict__["_save_batch"]
    yield
    WandbCallback._save_batch = original


def _save_and_log(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    tensor: torch.Tensor,
) -> tuple[list, dict]:
    """Run a batch through FastGen's media write + panel log path.

    ``_save_batch`` and ``_log_panels`` don't read callback state, so they are
    called unbound on a bare object instead of building a full callback.
    Returns the written ``MediaEntry`` list and what was passed to wandb.log.
    """
    logged: dict = {}
    monkeypatch.setattr(wandb_cb.wandb, "run", object())
    monkeypatch.setattr(wandb_cb.wandb, "log", lambda d, step=None: logged.update(d))
    cb = object()
    entries = WandbCallback._save_batch(
        cb,
        tmp_path,
        "student",
        tensor,
        0,
        [""] * tensor.shape[0],
        None,
        None,
        {"vid_format": "mp4"},
    )
    WandbCallback._log_panels(cb, entries, 10, "train", "")
    return entries, logged


@pytest.mark.parametrize("c", [1, 2, 4, 5])
def test_non_rgb_batch_logged_as_per_channel_panels(tmp_path, monkeypatch, c):
    b, h, w = 2, 8, 6
    names = [f"var{i}" for i in range(c)]
    _install_wandb_media_patch(names)
    tensor = torch.randn(b, c, h, w)

    entries, logged = _save_and_log(tmp_path, monkeypatch, tensor)

    assert len(entries) == b
    for e in entries:
        img = Image.open(e.path)
        assert img.mode == "RGB"
        # make_grid: 2px padding around and between panels; none for one panel.
        expected = (w, h) if c == 1 else (c * (w + 2) + 2, h + 4)
        assert img.size == expected
        assert e.prompt == "cols: " + " | ".join(names)
    tiles = logged["train_media/student/generation"]
    assert len(tiles) == b
    assert all(isinstance(t, wandb_cb.wandb.Image) for t in tiles)


def test_panels_are_per_channel_normalized(tmp_path, monkeypatch):
    names: list[str] = []
    _install_wandb_media_patch(names)
    names[:] = ["a", "b"]  # names filled after install are picked up
    h, w = 4, 4
    # Channel 0 spans [0, 1], channel 1 spans [1000, 1001]: each must use the
    # full gray range in its own panel.
    tensor = torch.zeros(1, 2, h, w)
    tensor[0, 0, :2] = 1.0
    tensor[0, 1] = 1000.0
    tensor[0, 1, 2:] = 1001.0

    entries, _ = _save_and_log(tmp_path, monkeypatch, tensor)

    arr = np.asarray(Image.open(entries[0].path))
    panel0 = arr[2 : 2 + h, 2 : 2 + w, 0]
    panel1 = arr[2 : 2 + h, 4 + w : 4 + 2 * w, 0]
    assert panel0[:2].min() == 255 and panel0[2:].max() == 0
    assert panel1[:2].max() == 0 and panel1[2:].min() == 255
    assert entries[0].prompt == "cols: a | b"


def test_rgb_batch_unchanged(tmp_path, monkeypatch):
    tensor = torch.rand(2, 3, 8, 6) * 2 - 1
    unpatched, _ = _save_and_log(tmp_path / "orig", monkeypatch, tensor)
    _install_wandb_media_patch(["x", "y", "z"])
    patched, _ = _save_and_log(tmp_path / "patched", monkeypatch, tensor)

    for a, b in zip(unpatched, patched):
        assert a.prompt == b.prompt == ""
        np.testing.assert_array_equal(
            np.asarray(Image.open(a.path)), np.asarray(Image.open(b.path))
        )


def test_install_twice_does_not_stack(tmp_path, monkeypatch):
    original = WandbCallback._save_batch
    _install_wandb_media_patch(["old"])
    _install_wandb_media_patch(["new0", "new1", "new2", "new3"])

    assert getattr(WandbCallback._save_batch, _ACE_ORIG_SAVE_BATCH_ATTR) is original
    entries, _ = _save_and_log(tmp_path, monkeypatch, torch.randn(1, 4, 8, 6))
    assert entries[0].prompt == "cols: new0 | new1 | new2 | new3"


@pytest.mark.parametrize(
    "shape, vae",
    [
        pytest.param((2, 4, 3, 8, 6), None, id="video"),
        pytest.param((2, 4, 8, 6), lambda x: x[:, :3], id="vae-latent"),
    ],
)
def test_video_and_vae_latents_pass_through(tmp_path, monkeypatch, shape, vae):
    """Only decoded 4D images are re-rendered; others reach save_media as-is."""
    seen: list = []
    monkeypatch.setattr(
        wandb_cb, "save_media", lambda output, *a, **kw: seen.append((output, kw))
    )
    _install_wandb_media_patch(["a", "b", "c", "d"])
    tensor = torch.randn(*shape)

    entries = WandbCallback._save_batch(
        object(), tmp_path, "student", tensor, 0, ["", ""], vae, None, {}
    )

    assert len(seen) == 1
    assert seen[0][0] is tensor
    assert seen[0][1]["vae"] is vae
    assert [e.prompt for e in entries] == ["", ""]
