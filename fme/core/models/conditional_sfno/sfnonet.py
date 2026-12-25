# flake8: noqa
# Copied from https://github.com/ai2cm/modulus/commit/22df4a9427f5f12ff6ac891083220e7f2f54d229
# Copyright (c) 2023, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import dataclasses
import math
from typing import Callable, Tuple

import torch
import torch.nn as nn

from torch.utils.checkpoint import checkpoint

from fme.core.distributed import Distributed

from fme.core.benchmark.timer import Timer, NullTimer

from .initialization import trunc_normal_

# wrap fft, to unify interface to spectral transforms
# import global convolution and non-linear spectral layers
# helpers
from .layers import (
    MLP,
    ConditionalLayerNorm,
    Context,
    ContextConfig,
    DropPath,
)
from .lora import LoRAConv2d
from .s2convolutions import SpectralConvS2, validate_spectral_ratio
from .makani.spectral_convolution import SpectralConv


def validate_pos_embed_rank(
    pos_embed_rank: int | None, pos_embed: bool, embed_dim: int
) -> None:
    if pos_embed_rank is None:
        return
    if pos_embed_rank < 1:
        raise ValueError(f"pos_embed_rank must be positive, got {pos_embed_rank}")
    if pos_embed_rank >= embed_dim:
        raise ValueError(
            f"pos_embed_rank ({pos_embed_rank}) must be less than embed_dim "
            f"({embed_dim}); at or above embed_dim the factorization is "
            "over-parameterized relative to the full positional embedding"
        )
    if not pos_embed:
        raise ValueError("pos_embed_rank requires pos_embed to be True")


class LowRankPositionalEmbedding(nn.Module):
    """Learned positional embedding factorized as a learned projection of a
    learned low-rank spatial basis.

    Uses rank * (H * W + embed_dim) parameters instead of embed_dim * H * W.
    Initialized so each element of the embedding has standard deviation
    0.02, matching the full positional embedding.

    Args:
        embed_dim: Number of channels of the embedding.
        rank: Number of spatial basis patterns.
        img_shape: Global spatial dimensions (lat, lon).
    """

    def __init__(self, embed_dim: int, rank: int, img_shape: Tuple[int, int]):
        super().__init__()
        self.basis = nn.Parameter(torch.zeros(rank, *img_shape))
        trunc_normal_(self.basis, std=0.02)
        self.weight = nn.Parameter(torch.zeros(embed_dim, rank))
        trunc_normal_(self.weight, std=rank**-0.5)

    def forward(self, h_slice: slice, w_slice: slice) -> torch.Tensor:
        """Return the (1, embed_dim, h, w) embedding on the given local slices."""
        basis = self.basis[:, h_slice, w_slice]
        return torch.einsum("cr,rhw->chw", self.weight, basis).unsqueeze(0)


@dataclasses.dataclass
class SFNONetConfig:
    """Configuration parameters for SphericalFourierNeuralOperatorNet.

    Attributes:
        embed_dim: Dimension of the embeddings.
        filter_type: Type of spectral filter to use ('linear', 'makani-linear',
            'local').
        scale_factor: Scale factor for input/output resolution. Must be 1
            (other values are not implemented for conditional layer norm).
        global_layer_norm: Whether to reduce along the spatial domain when
            applying layer normalization.
        num_layers: Number of Fourier Neural Operator blocks.
        use_mlp: Whether to use an MLP in each FNO block.
        mlp_ratio: Ratio of MLP hidden dimension to the embedding dimension.
        activation_function: Activation function name ('relu', 'gelu', 'silu').
        encoder_layers: Number of convolutional layers in the encoder/decoder.
        pos_embed: Whether to use a learned positional embedding.
        pos_embed_rank: If set, factorize the learned positional embedding
            as an embed_dim x pos_embed_rank projection of a pos_embed_rank
            x H x W learned spatial basis, instead of learning a full
            embed_dim x H x W tensor. Requires pos_embed and must be less
            than embed_dim. If None, the full positional embedding is used.
        drop_rate: Dropout rate.
        drop_path_rate: Stochastic depth rate (drop path).
        hard_thresholding_fraction: Fraction of spectral modes to retain.
        big_skip: Whether to use a big skip connection from input to decoder.
        checkpointing: Gradient checkpointing level (0=none, 1=encoder/decoder,
            3=all blocks).
        filter_num_groups: Number of groups in grouped spectral convolutions.
        filter_residual: Whether to filter residual connections through a
            SHT round-trip.
        filter_output: Whether to filter the output through a SHT round-trip.
        local_blocks: List of block indices to use local (DISCO) filters
            instead of spectral filters.
        normalize_big_skip: Whether to normalize the big skip connection.
        affine_norms: Whether to use element-wise affine parameters in the
            normalization layers.
        lora_rank: Rank of LoRA adaptations outside spectral convolutions.
            0 disables LoRA.
        lora_alpha: Strength of LoRA adaptations outside spectral convolutions.
            Defaults to lora_rank if None.
        spectral_lora_rank: Rank of LoRA adaptations for spectral convolutions.
            0 disables LoRA.
        spectral_lora_alpha: Strength of LoRA adaptations for spectral
            convolutions. Defaults to spectral_lora_rank if None.
        filter_preserves_global_mean: If True, the spectral filter preserves
            the l=0 (global mean) spherical harmonic coefficient, so that
            global mean changes can only result from local operations
            (norms, MLPs, skip connections).
        spectral_ratio: Fraction of embed_dim that participates in the
            spectral filter's SHT and per-mode complex weight. When < 1, a
            Conv1x1 down-projection is applied before forward_transform and
            a Conv1x1 up-projection is applied after inverse_transform, so
            the SHT and the (modes_lat x C x C) per-mode weight all operate
            on round(embed_dim * spectral_ratio) channels. When
            filter_residual is enabled, the round-trip residual also passes
            through the projections. Only supported for filter_type='linear'
            and incompatible with local_blocks.
        clip_latent_global_means: If True, the per-channel spatial mean of the
            post-encoder latent representation is tracked during training and,
            during eval, the latent is shifted so that mean falls within the
            observed envelope (a no-op for inputs whose mean is already
            inside it). The envelope is reset at the start of each training
            epoch (lazily, on the next training-mode forward) via
            ``request_latent_global_mean_envelope_reset``.
    """

    embed_dim: int = 256
    filter_type: str = "linear"
    scale_factor: int = 1
    global_layer_norm: bool = False
    num_layers: int = 12
    use_mlp: bool = True
    mlp_ratio: float = 2.0
    activation_function: str = "gelu"
    encoder_layers: int = 1
    pos_embed: bool = True
    pos_embed_rank: int | None = None
    drop_rate: float = 0.0
    drop_path_rate: float = 0.0
    hard_thresholding_fraction: float = 1.0
    big_skip: bool = True
    checkpointing: int = 0
    filter_num_groups: int = 1
    filter_residual: bool = False
    filter_output: bool = False
    local_blocks: list[int] | None = None
    normalize_big_skip: bool = False
    affine_norms: bool = False
    lora_rank: int = 0
    lora_alpha: float | None = None
    spectral_lora_rank: int = 0
    spectral_lora_alpha: float | None = None
    filter_preserves_global_mean: bool = False
    spectral_ratio: float = 1.0
    clip_latent_global_means: bool = False

    def __post_init__(self):
        validate_pos_embed_rank(self.pos_embed_rank, self.pos_embed, self.embed_dim)
        validate_spectral_ratio(
            self.spectral_ratio,
            self.embed_dim,
            self.filter_num_groups,
            filter_type=self.filter_type,
            local_blocks=bool(self.local_blocks),
        )


# heuristic for finding theta_cutoff
def _compute_cutoff_radius(nlat, kernel_shape, basis_type):
    theta_cutoff_factor = {
        "piecewise linear": 0.5,
        "morlet": 0.5,
        "isotropic morlet": 0.5,
        "zernike": math.sqrt(2.0),
    }

    return (
        (kernel_shape[0] + 1)
        * theta_cutoff_factor[basis_type]
        * math.pi
        / float(nlat - 1)
    )


class DiscreteContinuousConvS2(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()

        dist = Distributed.get_instance()
        self.conv = dist.get_disco_conv_s2(*args, **kwargs)

    def forward(self, x, timer: Timer = NullTimer()):
        return self.conv(x), x


class SpectralFilterLayer(nn.Module):
    """Spectral filter layer"""

    def __init__(
        self,
        forward_transform,
        inverse_transform,
        embed_dim,
        filter_type="linear",
        num_groups=1,
        filter_residual=False,
        lora_rank: int = 0,
        lora_alpha: float | None = None,
        preserve_global_mean: bool = False,
        spectral_ratio: float = 1.0,
    ):
        super(SpectralFilterLayer, self).__init__()

        if lora_rank != 0 and filter_type != "linear":
            raise NotImplementedError("LoRA is only supported for linear filter type.")

        if preserve_global_mean and filter_type != "linear":
            raise NotImplementedError(
                "preserve_global_mean is only supported for linear filter type."
            )

        if spectral_ratio < 1.0 and filter_type != "linear":
            raise NotImplementedError(
                "spectral_ratio < 1 is only supported for filter_type='linear'."
            )

        if filter_type == "non-linear":
            raise NotImplementedError("Non-linear spectral filters are not supported.")

        # spectral transform is passed to the module
        elif filter_type == "linear":
            self.filter = SpectralConvS2(
                forward_transform,
                inverse_transform,
                embed_dim,
                embed_dim,
                bias=True,
                filter_residual=filter_residual,
                lora_rank=lora_rank,
                lora_alpha=lora_alpha,
                num_groups=num_groups,
                preserve_global_mean=preserve_global_mean,
                spectral_ratio=spectral_ratio,
            )
        elif filter_type == "makani-linear":
            self.filter = SpectralConv(
                forward_transform,
                inverse_transform,
                embed_dim,
                embed_dim,
                operator_type="dhconv",
                num_groups=num_groups,
                bias=False,
                gain=1.0,
            )

        elif filter_type == "local":
            # heuristic for finding theta_cutoff
            theta_cutoff = 2 * _compute_cutoff_radius(
                nlat=forward_transform.nlat,
                kernel_shape=(3, 3),
                basis_type="morlet",
            )
            self.filter = DiscreteContinuousConvS2(
                embed_dim,
                embed_dim,
                in_shape=(forward_transform.nlat, forward_transform.nlon),
                out_shape=(inverse_transform.nlat, inverse_transform.nlon),
                kernel_shape=(3, 3),
                basis_type="morlet",
                basis_norm_mode="mean",
                groups=1,
                grid_in=forward_transform.grid,
                grid_out=inverse_transform.grid,
                bias=False,
                theta_cutoff=theta_cutoff,
            )
        else:
            raise (NotImplementedError)

    def forward(self, x, timer: Timer = NullTimer()):
        return self.filter(x, timer=timer)


class FourierNeuralOperatorBlock(nn.Module):
    """Fourier Neural Operator Block"""

    def __init__(
        self,
        forward_transform,
        inverse_transform,
        embed_dim,
        img_shape: Tuple[int, int],
        context_config: ContextConfig,
        filter_type="linear",
        global_layer_norm: bool = False,
        mlp_ratio=2.0,
        drop_rate=0.0,
        drop_path=0.0,
        act_layer=nn.GELU,
        inner_skip="linear",
        outer_skip=None,  # None, nn.linear or nn.Identity
        concat_skip=False,
        use_mlp=False,
        checkpointing=0,
        filter_residual=False,
        affine_norms=False,
        filter_num_groups: int = 1,
        lora_rank: int = 0,
        lora_alpha: float | None = None,
        spectral_lora_rank: int = 0,
        spectral_lora_alpha: float | None = None,
        filter_preserves_global_mean: bool = False,
        spectral_ratio: float = 1.0,
    ):
        super(FourierNeuralOperatorBlock, self).__init__()

        self.input_shape_loc = img_shape
        self.output_shape_loc = img_shape

        # norm layer
        self.norm0 = ConditionalLayerNorm(
            embed_dim,
            img_shape=self.input_shape_loc,
            global_layer_norm=global_layer_norm,
            context_config=context_config,
            elementwise_affine=affine_norms,
        )

        # convolution layer
        self.filter = SpectralFilterLayer(
            forward_transform,
            inverse_transform,
            embed_dim,
            filter_type,
            filter_residual=filter_residual,
            num_groups=filter_num_groups,
            lora_rank=spectral_lora_rank,
            lora_alpha=spectral_lora_alpha,
            preserve_global_mean=filter_preserves_global_mean,
            spectral_ratio=spectral_ratio,
        )

        if inner_skip == "linear":
            self.inner_skip = LoRAConv2d(
                embed_dim, embed_dim, 1, 1, lora_rank=lora_rank, lora_alpha=lora_alpha
            )
        elif inner_skip == "identity":
            self.inner_skip = nn.Identity()

        self.concat_skip = concat_skip

        if concat_skip and inner_skip is not None:
            self.inner_skip_conv = LoRAConv2d(
                2 * embed_dim,
                embed_dim,
                1,
                bias=False,
                lora_rank=lora_rank,
                lora_alpha=lora_alpha,
            )

        if filter_type == "linear" or filter_type == "real linear":
            self.act_layer = act_layer()

        # dropout
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        # norm layer
        self.norm1 = ConditionalLayerNorm(
            embed_dim,
            img_shape=self.output_shape_loc,
            global_layer_norm=global_layer_norm,
            context_config=context_config,
            elementwise_affine=affine_norms,
        )

        if use_mlp == True:
            mlp_hidden_dim = int(embed_dim * mlp_ratio)
            self.mlp = MLP(
                in_features=embed_dim,
                hidden_features=mlp_hidden_dim,
                act_layer=act_layer,
                drop_rate=drop_rate,
                checkpointing=checkpointing,
                lora_rank=lora_rank,
                lora_alpha=lora_alpha,
            )

        if outer_skip == "linear":
            self.outer_skip = LoRAConv2d(
                embed_dim, embed_dim, 1, 1, lora_rank=lora_rank, lora_alpha=lora_alpha
            )
        elif outer_skip == "identity":
            self.outer_skip = nn.Identity()

        if concat_skip and outer_skip is not None:
            self.outer_skip_conv = LoRAConv2d(
                2 * embed_dim,
                embed_dim,
                1,
                bias=False,
                lora_rank=lora_rank,
                lora_alpha=lora_alpha,
            )

    def forward(self, x, context_embedding, timer: Timer = NullTimer()):
        with timer.child("norm0") as norm0_timer:
            x_norm = torch.zeros_like(x)
            x_norm[..., : self.input_shape_loc[0], : self.input_shape_loc[1]] = (
                self.norm0(
                    x[..., : self.input_shape_loc[0], : self.input_shape_loc[1]],
                    context_embedding,
                    timer=norm0_timer,
                )
            )
        with timer.child("filter") as filter_timer:
            x, residual = self.filter(x_norm, timer=filter_timer)
        if hasattr(self, "inner_skip"):
            with timer.child("inner_skip"):
                if self.concat_skip:
                    x = torch.cat((x, self.inner_skip(residual)), dim=1)
                    x = self.inner_skip_conv(x)
                else:
                    x = x + self.inner_skip(residual)

        if hasattr(self, "act_layer"):
            with timer.child("activation"):
                x = self.act_layer(x)

        with timer.child("norm1") as norm1_timer:
            x_norm = torch.zeros_like(x)
            x_norm[..., : self.output_shape_loc[0], : self.output_shape_loc[1]] = (
                self.norm1(
                    x[..., : self.output_shape_loc[0], : self.output_shape_loc[1]],
                    context_embedding,
                    timer=norm1_timer,
                )
            )
            x = x_norm

        if hasattr(self, "mlp"):
            with timer.child("mlp"):
                x = self.mlp(x)

        x = self.drop_path(x)

        if hasattr(self, "outer_skip"):
            with timer.child("outer_skip"):
                if self.concat_skip:
                    x = torch.cat((x, self.outer_skip(residual)), dim=1)
                    x = self.outer_skip_conv(x)
                else:
                    x = x + self.outer_skip(residual)

        return x


class NoLayerNorm(nn.Module):
    def forward(self, x, context: Context):
        return x


def get_lat_lon_sfnonet(
    params: SFNONetConfig,
    in_chans: int,
    out_chans: int,
    img_shape: Tuple[int, int],
    data_grid: str = "equiangular",
    context_config: ContextConfig = ContextConfig(
        embed_dim_scalar=0,
        embed_dim_noise=0,
        embed_dim_labels=0,
        embed_dim_pos=0,
    ),
) -> "SphericalFourierNeuralOperatorNet":
    h, w = img_shape
    modes_lat = int(h * params.hard_thresholding_fraction)
    modes_lon = int((w // 2 + 1) * params.hard_thresholding_fraction)

    dist = Distributed.get_instance()

    trans_down = dist.get_sht(
        *img_shape, lmax=modes_lat, mmax=modes_lon, grid=data_grid
    )
    itrans_up = dist.get_isht(
        *img_shape, lmax=modes_lat, mmax=modes_lon, grid=data_grid
    )
    trans = dist.get_sht(
        *img_shape, lmax=modes_lat, mmax=modes_lon, grid="legendre-gauss"
    )
    itrans = dist.get_isht(h, w, lmax=modes_lat, mmax=modes_lon, grid="legendre-gauss")

    def get_pos_embed():
        pos_embed = nn.Parameter(torch.zeros(1, params.embed_dim, h, w))
        pos_embed.is_shared_mp = ["matmul"]
        trunc_normal_(pos_embed, std=0.02)
        return pos_embed

    net = SphericalFourierNeuralOperatorNet(
        params,
        img_shape=img_shape,
        in_chans=in_chans,
        out_chans=out_chans,
        context_config=context_config,
        trans_down=trans_down,
        itrans_up=itrans_up,
        trans=trans,
        itrans=itrans,
        get_pos_embed=get_pos_embed,
    )
    return net


class SphericalFourierNeuralOperatorNet(torch.nn.Module):
    """Spherical Fourier Neural Operator Network.

    Args:
        params: Model configuration. See ``SFNONetConfig`` for details.
        img_shape: Spatial dimensions (lat, lon) of the input data.
        get_pos_embed: Factory function that returns a learned positional
            embedding parameter.
        trans_down: Spherical harmonic transform from input grid to spectral
            space (used for the first layer).
        itrans_up: Inverse spherical harmonic transform from spectral space
            to the output grid (used for the last layer).
        trans: Spherical harmonic transform for intermediate layers.
        itrans: Inverse spherical harmonic transform for intermediate layers.
        in_chans: Number of input channels.
        out_chans: Number of output channels.
        context_config: Configuration for conditional context embeddings
            (scalar, noise, positional, labels).
    """

    def __init__(
        self,
        params: SFNONetConfig,
        img_shape: Tuple[int, int],
        get_pos_embed: Callable[[], nn.Parameter],
        trans_down: nn.Module,
        itrans_up: nn.Module,
        trans: nn.Module,
        itrans: nn.Module,
        in_chans: int,
        out_chans: int,
        context_config: ContextConfig = ContextConfig(
            embed_dim_scalar=0,
            embed_dim_labels=0,
            embed_dim_noise=0,
            embed_dim_pos=0,
        ),
    ):
        super(SphericalFourierNeuralOperatorNet, self).__init__()

        self.filter_type = params.filter_type
        self.filter_residual = params.filter_residual
        self.filter_output = params.filter_output
        self.mlp_ratio = params.mlp_ratio
        self.img_shape = img_shape
        self._spatial_h_slice, self._spatial_w_slice = (
            Distributed.get_instance().get_local_slices(self.img_shape)
        )
        if params.scale_factor != 1:
            raise NotImplementedError(
                "scale factor must be 1 as it is not implemented for "
                "conditional layer normalization"
            )
        self.global_layer_norm = params.global_layer_norm
        self.in_chans = in_chans
        self.out_chans = out_chans
        self.embed_dim = params.embed_dim
        self.num_layers = params.num_layers
        self.use_mlp = params.use_mlp
        self.encoder_layers = params.encoder_layers
        self._use_pos_embed = params.pos_embed
        self.big_skip = params.big_skip
        self.checkpointing = params.checkpointing
        if params.local_blocks is not None:
            self.local_blocks = [
                i for i in range(self.num_layers) if i in params.local_blocks
            ]
        else:
            self.local_blocks = []
        self.affine_norms = params.affine_norms
        self.filter_num_groups = params.filter_num_groups
        self.lora_rank = params.lora_rank
        self.lora_alpha = params.lora_alpha
        self.spectral_lora_rank = params.spectral_lora_rank
        self.spectral_lora_alpha = params.spectral_lora_alpha
        self.filter_preserves_global_mean = params.filter_preserves_global_mean
        self.spectral_ratio = params.spectral_ratio

        self.trans_down = trans_down
        self.itrans_up = itrans_up
        self.trans = trans
        self.itrans = itrans

        if self.filter_residual:
            self.residual_filter_down = self.trans_down
            self.residual_filter_up = self.itrans_up
        else:
            self.residual_filter_down = nn.Identity()
            self.residual_filter_up = nn.Identity()

        if self.filter_output:
            self.filter_output_down = self.trans_down
            self.filter_output_up = self.itrans_up
        else:
            self.filter_output_down = nn.Identity()
            self.filter_output_up = nn.Identity()

        # determine activation function
        activation_functions = {"relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU}
        if params.activation_function not in activation_functions:
            raise ValueError(
                f"Unknown activation function {params.activation_function}"
            )
        act_layer = activation_functions[params.activation_function]

        # encoder
        encoder_hidden_dim = self.embed_dim
        current_dim = self.in_chans
        encoder_modules = []
        for i in range(self.encoder_layers):
            encoder_modules.append(
                LoRAConv2d(
                    current_dim,
                    encoder_hidden_dim,
                    1,
                    bias=True,
                    lora_rank=self.lora_rank,
                    lora_alpha=self.lora_alpha,
                )
            )
            encoder_modules.append(act_layer())
            current_dim = encoder_hidden_dim
        encoder_modules.append(
            LoRAConv2d(
                current_dim,
                self.embed_dim,
                1,
                bias=False,
                lora_rank=self.lora_rank,
                lora_alpha=self.lora_alpha,
            )
        )
        self.encoder = nn.Sequential(*encoder_modules)

        # dropout
        self.pos_drop = (
            nn.Dropout(p=params.drop_rate) if params.drop_rate > 0.0 else nn.Identity()
        )
        dpr = [
            x.item() for x in torch.linspace(0, params.drop_path_rate, self.num_layers)
        ]

        # FNO blocks
        self.blocks = nn.ModuleList([])
        for i in range(self.num_layers):
            if i in self.local_blocks:
                block_filter_type = "local"
            else:
                block_filter_type = self.filter_type

            first_layer = i == 0
            last_layer = i == self.num_layers - 1

            forward_transform = self.trans_down if first_layer else self.trans
            inverse_transform = self.itrans_up if last_layer else self.itrans

            inner_skip = "linear"
            outer_skip = "identity"

            block = FourierNeuralOperatorBlock(
                forward_transform,
                inverse_transform,
                self.embed_dim,
                img_shape=self.img_shape,
                context_config=context_config,
                filter_type=block_filter_type,
                global_layer_norm=self.global_layer_norm,
                mlp_ratio=self.mlp_ratio,
                drop_rate=params.drop_rate,
                drop_path=dpr[i],
                act_layer=act_layer,
                inner_skip=inner_skip,
                outer_skip=outer_skip,
                use_mlp=self.use_mlp,
                checkpointing=self.checkpointing,
                filter_residual=self.filter_residual,
                affine_norms=self.affine_norms,
                filter_num_groups=self.filter_num_groups,
                lora_rank=self.lora_rank,
                lora_alpha=self.lora_alpha,
                spectral_lora_rank=self.spectral_lora_rank,
                spectral_lora_alpha=self.spectral_lora_alpha,
                filter_preserves_global_mean=self.filter_preserves_global_mean,
                spectral_ratio=self.spectral_ratio,
            )

            self.blocks.append(block)

        # decoder
        decoder_hidden_dim = self.embed_dim
        current_dim = self.embed_dim + self.big_skip * self.in_chans
        decoder_modules = []
        for i in range(self.encoder_layers):
            decoder_modules.append(
                LoRAConv2d(
                    current_dim,
                    decoder_hidden_dim,
                    1,
                    bias=True,
                    lora_rank=self.lora_rank,
                    lora_alpha=self.lora_alpha,
                )
            )
            decoder_modules.append(act_layer())
            current_dim = decoder_hidden_dim
        decoder_modules.append(
            LoRAConv2d(
                current_dim,
                self.out_chans,
                1,
                bias=False,
                lora_rank=self.lora_rank,
                lora_alpha=self.lora_alpha,
            )
        )
        self.decoder = nn.Sequential(*decoder_modules)

        # learned position embedding
        self.pos_embed: nn.Parameter | None = None
        self.low_rank_pos_embed: LowRankPositionalEmbedding | None = None
        if self._use_pos_embed:
            if params.pos_embed_rank is None:
                self.pos_embed = get_pos_embed()
            else:
                self.low_rank_pos_embed = LowRankPositionalEmbedding(
                    self.embed_dim, params.pos_embed_rank, self.img_shape
                )

        if params.normalize_big_skip:
            self.norm_big_skip = ConditionalLayerNorm(
                in_chans,
                img_shape=self.img_shape,
                global_layer_norm=self.global_layer_norm,
                context_config=context_config,
                elementwise_affine=self.affine_norms,
            )
        else:
            self.norm_big_skip = NoLayerNorm()

        self._clip_latent_global_means = params.clip_latent_global_means
        if self._clip_latent_global_means:
            self.register_buffer(
                "_gm_min",
                torch.full((1, self.embed_dim, 1, 1), float("inf")),
            )
            self.register_buffer(
                "_gm_max",
                torch.full((1, self.embed_dim, 1, 1), float("-inf")),
            )
            # Lazy reset flag: when True, the next training-mode forward
            # fills the envelope with sentinels before applying its own
            # update. Kept as a plain attribute (not a buffer) so it does
            # not persist across checkpoint round-trips; the trainer is
            # responsible for re-requesting a reset at epoch boundaries.
            self._gm_reset_pending: bool = False

    @torch.jit.ignore
    def no_weight_decay(self):  # pragma: no cover
        """Helper"""
        return {"pos_embed", "cls_token"}

    def request_latent_global_mean_envelope_reset(self) -> None:
        """Mark the envelope to be reset on the next training-mode forward.

        The reset is lazy so that any eval/inference calls between this
        request and the next training forward still use the prior envelope.
        """
        if self._clip_latent_global_means:
            self._gm_reset_pending = True

    def _forward_features(self, x: torch.Tensor, context: Context):
        for blk in self.blocks:
            if self.checkpointing >= 3:
                x = checkpoint(blk, x, context, use_reentrant=False)
            else:
                x = blk(x, context)

        return x

    def forward(self, x: torch.Tensor, context: Context):
        # save big skip
        if self.big_skip:
            residual = self.residual_filter_up(self.residual_filter_down(x))
            residual = self.norm_big_skip(residual, context=context)

        if self.checkpointing >= 1:
            x = checkpoint(self.encoder, x, use_reentrant=False)
        else:
            x = self.encoder(x)

        if self.pos_embed is not None:
            x = x + self.pos_embed[..., self._spatial_h_slice, self._spatial_w_slice]
        elif self.low_rank_pos_embed is not None:
            x = x + self.low_rank_pos_embed(
                self._spatial_h_slice, self._spatial_w_slice
            )

        # maybe clean the padding just in case

        x = self.pos_drop(x)

        if self._clip_latent_global_means:
            global_means = x.mean(dim=(-2, -1), keepdim=True)
            if self.training:
                with torch.no_grad():
                    if self._gm_reset_pending:
                        self._gm_min.fill_(float("inf"))
                        self._gm_max.fill_(float("-inf"))
                        self._gm_reset_pending = False
                    batch_min = global_means.detach().amin(dim=0, keepdim=True)
                    batch_max = global_means.detach().amax(dim=0, keepdim=True)
                    dist = Distributed.get_instance()
                    dist.reduce_min(batch_min)
                    dist.reduce_max(batch_max)
                    self._gm_min.copy_(torch.minimum(self._gm_min, batch_min))
                    self._gm_max.copy_(torch.maximum(self._gm_max, batch_max))
            else:
                # shift mean into last-epoch envelope; torch.where avoids a graph break
                envelope_set = torch.isfinite(self._gm_max).all()
                clipped = torch.clamp(global_means, min=self._gm_min, max=self._gm_max)
                shift = torch.where(
                    envelope_set,
                    clipped - global_means,
                    torch.zeros_like(global_means),
                )
                x = x + shift

        x = self._forward_features(x, context)

        if self.big_skip:
            x = torch.cat((x, residual), dim=1)

        if self.checkpointing >= 1:
            x = checkpoint(self.decoder, x, use_reentrant=False)
        else:
            x = self.decoder(x)

        x = self.filter_output_up(self.filter_output_down(x))

        return x
