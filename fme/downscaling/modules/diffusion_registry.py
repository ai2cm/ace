import dataclasses
from collections.abc import Callable, Mapping
from typing import Any, Literal, Protocol

import torch

from fme.core import dacite
from fme.downscaling.modules.physicsnemo_unets_v1 import SongUNet
from fme.downscaling.modules.physicsnemo_unets_v2 import SongUNetv2, apex_available
from fme.downscaling.modules.preconditioners import EDMPrecond
from fme.downscaling.modules.unet_diffusion import UNetDiffusionModule
from fme.downscaling.modules.utils import validate_shape

FineShapeValidator = Callable[[tuple[int, int]], None]
"""Raises if a module cannot operate on inputs of the given fine (lat, lon) shape."""


# TODO: Look into why we need to take in coarse and not target shape
class ModuleConfig(Protocol):
    def build(
        self,
        n_in_channels: int,
        n_out_channels: int,
        coarse_shape: tuple[int, int],
        downscale_factor: int,
        sigma_data: float,
        use_amp_bf16: bool = False,
    ) -> torch.nn.Module: ...

    def validate_fine_shape(self, fine_shape: tuple[int, int]) -> None:
        """Raise if the built module cannot operate on inputs of ``fine_shape``."""
        ...


@dataclasses.dataclass
class PreBuiltBuilder:
    module: torch.nn.Module

    def build(
        self,
        n_in_channels: int,
        n_out_channels: int,
        coarse_shape: tuple[int, int],
        downscale_factor: int,
        sigma_data: float,
        use_amp_bf16: bool = False,
    ) -> torch.nn.Module:
        return self.module

    def validate_fine_shape(self, fine_shape: tuple[int, int]) -> None:
        # Shape constraints of an arbitrary prebuilt module are unknown.
        pass


@dataclasses.dataclass
class UNetDiffusionSong:
    model_channels: int = 128
    channel_mult: list[int] = dataclasses.field(default_factory=lambda: [1, 2, 2, 2])

    channel_mult_emb: int = 4
    num_blocks: int = 4
    attn_resolutions: list[int] = dataclasses.field(default_factory=lambda: [16])
    dropout: float = 0.10
    label_dropout: int = 0

    embedding_type: str = "positional"
    channel_mult_noise: int = 1
    encoder_type: str = "standard"
    decoder_type: str = "standard"
    resample_filter: list[int] = dataclasses.field(default_factory=lambda: [1, 1])
    bottleneck_attention: bool = True

    def build(
        self,
        n_in_channels: int,
        n_out_channels: int,
        coarse_shape: tuple[int, int],
        downscale_factor: int,
        sigma_data: float,
        use_amp_bf16: bool = False,
    ):
        target_height, target_width = [s * downscale_factor for s in coarse_shape]
        # number of input channels = latents (num desired outputs) + conditioning fields
        n_in_channels_conditioned = n_in_channels + n_out_channels
        unet = SongUNet(
            min(target_height, target_width),
            n_in_channels_conditioned,
            n_out_channels,
            model_channels=self.model_channels,
            channel_mult=self.channel_mult,
            channel_mult_emb=self.channel_mult_emb,
            num_blocks=self.num_blocks,
            attn_resolutions=self.attn_resolutions,
            dropout=self.dropout,
            label_dropout=self.label_dropout,
            embedding_type=self.embedding_type,
            channel_mult_noise=self.channel_mult_noise,
            encoder_type=self.encoder_type,
            decoder_type=self.decoder_type,
            resample_filter=self.resample_filter,
            bottleneck_attention=self.bottleneck_attention,
        )
        return UNetDiffusionModule(
            EDMPrecond(
                unet,
                sigma_data=sigma_data,
            ),
            use_amp_bf16=use_amp_bf16,
        )

    def validate_fine_shape(self, fine_shape: tuple[int, int]) -> None:
        """
        Raise if ``fine_shape`` cannot be halved once per downsampling level
        of the U-Net, which is required for the decoder skip connections.
        """
        validate_shape(fine_shape, levels=len(self.channel_mult))


@dataclasses.dataclass
class UNetDiffusionSongv2:
    model_channels: int = 128
    channel_mult: list[int] = dataclasses.field(default_factory=lambda: [1, 2, 2, 2])

    channel_mult_emb: int = 4
    num_blocks: int = 4
    attn_resolutions: list[int] = dataclasses.field(default_factory=lambda: [16])
    dropout: float = 0.10
    label_dropout: int = 0

    embedding_type: Literal["fourier", "positional", "zero"] = "positional"
    channel_mult_noise: int = 1
    encoder_type: Literal["standard", "skip", "residual"] = "standard"
    decoder_type: Literal["standard", "skip"] = "standard"
    resample_filter: list[int] = dataclasses.field(default_factory=lambda: [1, 1])
    act: str = "silu"
    use_apex_gn: bool = True
    bottleneck_attention: bool = True

    def build(
        self,
        n_in_channels: int,
        n_out_channels: int,
        coarse_shape: tuple[int, int],
        downscale_factor: int,
        sigma_data: float,
        use_amp_bf16: bool = True,
    ):
        target_height, target_width = [s * downscale_factor for s in coarse_shape]
        # number of input channels = latents (num desired outputs) + conditioning fields
        n_in_channels_conditioned = n_in_channels + n_out_channels

        if self.use_apex_gn and not apex_available():
            raise ValueError("'apex' is not installed, set `use_apex_gn=False`")

        unet = SongUNetv2(
            min(target_height, target_width),
            n_in_channels_conditioned,
            n_out_channels,
            model_channels=self.model_channels,
            channel_mult=self.channel_mult,
            channel_mult_emb=self.channel_mult_emb,
            num_blocks=self.num_blocks,
            attn_resolutions=self.attn_resolutions,
            dropout=self.dropout,
            label_dropout=self.label_dropout,
            embedding_type=self.embedding_type,
            channel_mult_noise=self.channel_mult_noise,
            encoder_type=self.encoder_type,
            decoder_type=self.decoder_type,
            resample_filter=self.resample_filter,
            act=self.act,
            use_apex_gn=self.use_apex_gn,
            amp_mode=use_amp_bf16,
            bottleneck_attention=self.bottleneck_attention,
        )
        module = UNetDiffusionModule(
            EDMPrecond(
                unet,
                sigma_data=sigma_data,
            ),
            use_amp_bf16=use_amp_bf16,
            channels_last=self.use_apex_gn,
        )
        return module

    def validate_fine_shape(self, fine_shape: tuple[int, int]) -> None:
        """
        Raise if ``fine_shape`` cannot be halved once per downsampling level
        of the U-Net, which is required for the decoder skip connections.
        """
        validate_shape(fine_shape, levels=len(self.channel_mult))


@dataclasses.dataclass
class DiffusionModuleRegistrySelector:
    """
    Model architecture selector for diffusion models.

    Parameters:
        type: key of the model architecture to use
        config: configuration for the model architecture
        expects_interpolated_input: whether the model expects interpolated input
            to the target resolution
    """

    type: str
    config: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    expects_interpolated_input: bool | None = None

    def __post_init__(self):
        if self.type == "prebuilt" and self.expects_interpolated_input is None:
            raise ValueError(
                "If using a prebuilt module, you must specify whether it expects "
                "interpolated input."
            )
        if self.expects_interpolated_input is None:
            self.expects_interpolated_input = EXPECTS_INTERPOLATED.get(self.type, False)

    def build(
        self,
        n_in_channels: int,
        n_out_channels: int,
        coarse_shape: tuple[int, int],
        downscale_factor: int,
        sigma_data: float,
        use_amp_bf16: bool = False,
    ) -> torch.nn.Module:
        return self._get_module_config().build(
            n_in_channels=n_in_channels,
            n_out_channels=n_out_channels,
            coarse_shape=coarse_shape,
            downscale_factor=downscale_factor,
            sigma_data=sigma_data,
            use_amp_bf16=use_amp_bf16,
        )

    def get_fine_shape_validator(self) -> FineShapeValidator:
        """
        Return a validator that raises if the module built by this selector
        cannot operate on inputs of a given fine shape.
        """
        return self._get_module_config().validate_fine_shape

    def _get_module_config(self) -> ModuleConfig:
        return dacite.from_dict(
            data_class=NET_REGISTRY[self.type],
            data=self.config,
            config=dacite.Config(strict=True),
        )


NET_REGISTRY: Mapping[str, type[ModuleConfig]] = {
    "unet_diffusion_song": UNetDiffusionSong,
    "unet_diffusion_song_v2": UNetDiffusionSongv2,
    "prebuilt": PreBuiltBuilder,
}


EXPECTS_INTERPOLATED = {
    "unet_diffusion_song": True,
    "unet_diffusion_song_v2": True,
}
