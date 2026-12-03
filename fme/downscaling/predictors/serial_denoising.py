import dataclasses
from collections.abc import Mapping
from typing import Any

import torch

from fme.core.coordinates import LatLonCoordinates
from fme.core.packer import Packer
from fme.core.typing_ import TensorDict, TensorMapping
from fme.downscaling.data import BatchData, PairedBatchData, StaticInputs
from fme.downscaling.metrics_and_maths import filter_tensor_mapping
from fme.downscaling.models import (
    CheckpointModelConfig,
    DiffusionModel,
    ModelOutputs,
    _repeat_batch_by_samples,
)
from fme.downscaling.requirements import DataRequirements
from fme.downscaling.samplers import boundary_aligned_t_list, fastgen_sampler
from fme.downscaling.samplers import stochastic_sampler as edm_sampler


@dataclasses.dataclass
class DenoisingExpertCheckpointConfig:
    """
    One expert checkpoint and the sigma interval (inclusive) it handles.
    """

    checkpoint_config: CheckpointModelConfig
    sigma_min: float
    sigma_max: float


def _validate_sigma_ranges(sigma_ranges: list[tuple[float, float]]) -> None:
    if not sigma_ranges:
        raise ValueError("sigma_ranges must contain at least one entry.")
    for s_min, s_max in sigma_ranges:
        if s_min >= s_max:
            raise ValueError(
                f"Each range needs sigma_min < sigma_max; got " f"[{s_min}, {s_max}]."
            )
    for i in range(len(sigma_ranges) - 1):
        if sigma_ranges[i][0] >= sigma_ranges[i + 1][0]:
            raise ValueError("sigma_ranges must be sorted by sigma_min ascending.")
    for i in range(len(sigma_ranges) - 1):
        if sigma_ranges[i][1] != sigma_ranges[i + 1][0]:
            raise ValueError(
                "Sigma ranges must be contiguous: "
                f"sigma_ranges[{i}] max ({sigma_ranges[i][1]}) must equal "
                f"sigma_ranges[{i + 1}] min ({sigma_ranges[i + 1][0]}). "
                "List ranges in ascending sigma order."
            )


def _validate_experts_compatible(experts: list[DiffusionModel]) -> None:
    primary = experts[0]
    for m in experts[1:]:
        if m.metadata != primary.metadata:
            raise ValueError(
                "All experts must share the same metadata; "
                f"got {m.metadata} vs {primary.metadata}."
            )


class _SigmaDispatchModule:
    """
    Routes ``net(x, x_lr, sigma)`` to the expert whose inclusive sigma range
    contains ``sigma``. At a boundary shared by two experts, the one with the
    smaller ``sigma_max`` (lower-noise segment) is used. If sigma is outside
    the range of all experts, the nearest boundary expert is used.

    Assumes the sigma ranges and corresponding modules are sorted by
    sigma_min ascending.
    """

    def __init__(
        self,
        sigma_ranges: list[tuple[float, float]],
        modules: list[torch.nn.Module],
    ) -> None:
        if len(sigma_ranges) != len(modules):
            raise ValueError("sigma_ranges and modules must have the same length.")
        self._entries: list[tuple[float, float, torch.nn.Module]] = list(
            zip(
                [lo for lo, _ in sigma_ranges],
                [hi for _, hi in sigma_ranges],
                modules,
                strict=True,
            )
        )
        _validate_sigma_ranges(sigma_ranges)

        self._min_sigma = sigma_ranges[0][0]
        self._max_sigma = sigma_ranges[-1][1]

    def __call__(
        self,
        x: torch.Tensor,
        x_lr: torch.Tensor,
        sigma: torch.Tensor,
    ) -> torch.Tensor:
        s = float(sigma.item())
        candidates: list[tuple[float, float, torch.nn.Module]] = [
            (lo, hi, module) for lo, hi, module in self._entries if lo <= s <= hi
        ]
        if not candidates:
            # Clamp to the nearest boundary expert when sigma falls outside
            # all registered ranges (below the global min or above the global max).
            if s < min(lo for lo, _, _ in self._entries):
                _, _, module = self._entries[0]
                return module(x, x_lr, sigma)
            else:
                _, _, module = self._entries[-1]
                return module(x, x_lr, sigma)
        # if on boundary, uses expert with the smallest sigma_max
        _lo, _hi, module = candidates[0]
        return module(x, x_lr, sigma)


@dataclasses.dataclass
class DenoisingMoEConfig:
    """
    Configuration for mixture of experts specializing in different parts of
    the denoising schedule.
    Loads multiple checkpoints and route denoising steps to the expert whose
    sigma range contains the current noise level.

    ``denoising_range_configs`` must list non-overlapping contiguous intervals.
    The overall schedule bounds are the minimum ``sigma_min`` and maximum ``sigma_max``
    across all ranges.

    Parameters:
        denoising_expert_configs: One entry per expert (checkpoint + sigma range).
        num_diffusion_generation_steps: EDM sampler step count for the full schedule.
        churn: EDM sampler churn (stochasticity) for the full schedule. Default 0.0.
    """

    denoising_expert_configs: list[DenoisingExpertCheckpointConfig]
    num_diffusion_generation_steps: int
    churn: float = 0.0

    def __post_init__(self) -> None:
        self.denoising_expert_configs = sorted(
            self.denoising_expert_configs, key=lambda c: c.sigma_min
        )

    def build(self) -> "DenoisingMoEPredictor":
        experts = [rc.checkpoint_config.build() for rc in self.denoising_expert_configs]
        sigma_ranges = [
            (rc.sigma_min, rc.sigma_max) for rc in self.denoising_expert_configs
        ]
        expert_renames = [
            rc.checkpoint_config.rename for rc in self.denoising_expert_configs
        ]
        return DenoisingMoEPredictor(
            experts=experts,
            sigma_ranges=sigma_ranges,
            num_diffusion_generation_steps=self.num_diffusion_generation_steps,
            churn=self.churn,
            expert_renames=expert_renames,
        )

    @property
    def data_requirements(self) -> DataRequirements:
        return self.denoising_expert_configs[0].checkpoint_config.data_requirements


class DenoisingMoEPredictor:
    """
    Mixture of ``DiffusionModel`` experts, each used for part of the EDM sigma
    schedule. Behaves like ``DiffusionModel`` for generation and patching.
    """

    def __init__(
        self,
        experts: list[DiffusionModel],
        sigma_ranges: list[tuple[float, float]],
        num_diffusion_generation_steps: int,
        churn: float,
        expert_renames: list[dict[str, str] | None] | None = None,
    ) -> None:
        if not experts:
            raise ValueError("experts must be non-empty.")
        if len(experts) != len(sigma_ranges):
            raise ValueError("experts and sigma_ranges must have the same length.")
        if expert_renames is not None and len(expert_renames) != len(experts):
            raise ValueError("expert_renames and experts must have the same length.")

        _validate_experts_compatible(experts)
        self._experts = experts
        self._primary = experts[0]
        self._sigma_ranges = sigma_ranges
        _validate_sigma_ranges(sigma_ranges)
        self._sigma_schedule_min = sigma_ranges[0][0]
        self._sigma_schedule_max = sigma_ranges[-1][1]
        self._num_diffusion_generation_steps = num_diffusion_generation_steps
        self._churn = churn
        self._expert_renames = expert_renames
        self._dispatch_module = _SigmaDispatchModule(
            sigma_ranges,
            [e.module for e in experts],
        )

    @property
    def modules(self) -> torch.nn.ModuleList:
        return torch.nn.ModuleList([e.module for e in self._experts])

    @property
    def coarse_shape(self) -> tuple[int, int]:
        return self._primary.coarse_shape

    @property
    def downscale_factor(self) -> int:
        return self._primary.downscale_factor

    @property
    def fine_shape(self) -> tuple[int, int]:
        return self._primary.fine_shape

    @property
    def requires_training_patch_shape(self) -> bool:
        # Experts are validated to share metadata, including upsampling.
        return self._primary.requires_training_patch_shape

    def validate_input_shape(self, input_shape: tuple[int, int]) -> None:
        # Experts may differ in architecture, so validate each one.
        for expert in self._experts:
            expert.validate_input_shape(input_shape)

    @property
    def full_fine_coords(self) -> LatLonCoordinates:
        return self._primary.full_fine_coords

    @property
    def static_inputs(self) -> StaticInputs | None:
        return self._primary.static_inputs

    @property
    def out_packer(self) -> Packer:
        return self._primary.out_packer

    def get_fine_coords_for_batch(self, batch: BatchData) -> LatLonCoordinates:
        return self._primary.get_fine_coords_for_batch(batch)

    def with_rolled_lon(self, coarse_lon: torch.Tensor) -> "DenoisingMoEPredictor":
        """New predictor with every expert's coords rolled to match coarse_lon.

        All experts are rolled (not just the primary) so the shared-grid invariant
        enforced in __init__ still holds -- nothing relies on the non-primary
        experts' coordinates being left unrolled. Rebuilt through __init__ so
        _dispatch_module is reconstructed from the rolled experts. Returns self
        unchanged when no roll is needed.
        """
        rolled = [expert.with_rolled_lon(coarse_lon) for expert in self._experts]
        if all(r is e for r, e in zip(rolled, self._experts)):
            return self
        return DenoisingMoEPredictor(
            experts=rolled,
            sigma_ranges=self._sigma_ranges,
            num_diffusion_generation_steps=self._num_diffusion_generation_steps,
            churn=self._churn,
            expert_renames=self._expert_renames,
        )

    @torch.no_grad()
    def generate(
        self,
        coarse_data: TensorMapping,
        static_inputs: StaticInputs | None,
        n_samples: int = 1,
    ) -> tuple[TensorDict, torch.Tensor, list[torch.Tensor]]:
        inputs, latents = self._primary.prepare_generation_inputs(
            coarse_data, static_inputs, n_samples
        )
        generated_norm, latent_steps = edm_sampler(
            self._dispatch_module,
            latents,
            inputs,
            S_churn=self._churn,
            sigma_min=self._sigma_schedule_min,
            sigma_max=self._sigma_schedule_max,
            num_steps=self._num_diffusion_generation_steps,
        )
        generated, generated_norm = self._primary.postprocess_generated(
            generated_norm, coarse_data, n_samples
        )
        return generated, generated_norm, latent_steps

    @torch.no_grad()
    def generate_on_batch_no_target(
        self,
        batch: BatchData,
        n_samples: int = 1,
    ) -> TensorDict:
        _static_inputs = self._primary._subset_static_if_available(batch)
        generated, _, _ = self.generate(batch.data, _static_inputs, n_samples)
        return generated

    @torch.no_grad()
    def generate_on_batch(
        self,
        batch: PairedBatchData,
        n_samples: int = 1,
    ) -> ModelOutputs:
        _static_inputs = self._primary._subset_static_if_available(batch.coarse)
        coarse, fine = batch.coarse.data, batch.fine.data
        generated, generated_norm, latent_steps = self.generate(
            coarse, _static_inputs, n_samples
        )

        targets_norm = self._primary.out_packer.pack(
            self._primary.normalizer.fine.normalize(dict(fine)),
            axis=self._primary._channel_axis,
        )
        targets_norm = _repeat_batch_by_samples(targets_norm, n_samples)

        targets = filter_tensor_mapping(
            batch.fine.data, set(self._primary.out_packer.names)
        )
        targets = {k: v.unsqueeze(1) for k, v in targets.items()}

        [loss_component] = self._primary.loss(generated_norm, targets_norm)
        loss = loss_component.loss.mean()
        return ModelOutputs(
            prediction=generated, target=targets, loss=loss, latent_steps=latent_steps
        )

    def get_state(self) -> Mapping[str, Any]:
        """Serialize to a single state dict reloadable via
        ``DenoisingMoECheckpointConfig``.

        Contains each expert's full ``DiffusionModel`` state plus the MoE-level
        routing and sampler parameters and the per-expert rename mappings (from
        the original ``CheckpointModelConfig``s) so the reloaded predictor
        exposes the same runtime variable names.
        """
        return {
            "experts": [expert.get_state() for expert in self._experts],
            "sigma_ranges": [list(r) for r in self._sigma_ranges],
            "num_diffusion_generation_steps": self._num_diffusion_generation_steps,
            "churn": self._churn,
            "expert_renames": self._expert_renames,
        }

    def save(self, path: str) -> None:
        torch.save(self.get_state(), path)

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> "DenoisingMoEPredictor":
        expert_states = state["experts"]
        expert_renames = state.get("expert_renames") or [None] * len(expert_states)
        experts = [
            DiffusionModel.from_state(s, rename=r)
            for s, r in zip(expert_states, expert_renames, strict=True)
        ]
        sigma_ranges = [(float(lo), float(hi)) for lo, hi in state["sigma_ranges"]]
        return cls(
            experts=experts,
            sigma_ranges=sigma_ranges,
            num_diffusion_generation_steps=int(state["num_diffusion_generation_steps"]),
            churn=float(state["churn"]),
            expert_renames=list(expert_renames),
        )


@dataclasses.dataclass
class DenoisingMoEBundledConfig:
    """
    Loads a ``DenoisingMoEPredictor`` from a single bundled checkpoint produced
    by ``DenoisingMoEPredictor.save``. The bundle contains every expert's
    weights and config plus the MoE-level sigma ranges and sampler parameters,
    so no original per-expert checkpoint paths are required.

    Handles both teacher and distilled-student bundles: ``build`` dispatches on
    the bundle's persisted ``sampler_type`` tag, returning a
    ``DenoisingMoEStudentPredictor`` (fastgen predict-x0-renoise cascade) for a
    student bundle and a ``DenoisingMoEPredictor`` (EDM Heun grid) otherwise.
    A single config avoids a union-ambiguity between two bundle configs that
    would share the same ``mixture_of_experts_path`` field.

    Parameters:
        mixture_of_experts_path: Path to a bundle written by
            ``DenoisingMoEPredictor.save`` (teacher) or
            ``DenoisingMoEStudentPredictor.save`` (distilled student). Named
            distinctly from ``CheckpointModelConfig.checkpoint_path`` so the two
            configs are unambiguous when used as alternatives in a YAML model
            union.
    """

    mixture_of_experts_path: str

    def __post_init__(self) -> None:
        self._state_is_loaded = False
        self._state: Mapping[str, Any] | None = None

    @property
    def _bundle(self) -> Mapping[str, Any]:
        if not self._state_is_loaded:
            self._state = torch.load(
                self.mixture_of_experts_path,
                map_location="cpu",
                weights_only=False,
            )
            self._state_is_loaded = True
        assert self._state is not None
        return self._state

    def build(self) -> "DenoisingMoEPredictor":
        # Dispatch on the persisted format tag: student bundles carry
        # ``sampler_type == "fastgen_cascade"`` and load a cascade predictor;
        # teacher bundles (no tag) load the EDM predictor. Backward compatible
        # with pre-existing teacher bundles that lack the key.
        if (
            self._bundle.get("sampler_type")
            == DenoisingMoEStudentPredictor._SAMPLER_TYPE
        ):
            predictor: DenoisingMoEPredictor = DenoisingMoEStudentPredictor.from_state(
                self._bundle
            )
        else:
            predictor = DenoisingMoEPredictor.from_state(self._bundle)
        for expert in predictor._experts:
            expert.module.eval()
        return predictor

    @property
    def data_requirements(self) -> DataRequirements:
        expert_config = self._bundle["experts"][0]["config"]
        renames = self._bundle.get("expert_renames") or [None]
        rename = renames[0] or {}
        in_names = [rename.get(n, n) for n in expert_config["in_names"]]
        out_names = [rename.get(n, n) for n in expert_config["out_names"]]
        return DataRequirements(
            fine_names=out_names,
            coarse_names=list(set(in_names).union(out_names)),
            n_timesteps=1,
            use_fine_topography=expert_config["use_fine_topography"],
        )


class DenoisingMoEStudentPredictor(DenoisingMoEPredictor):
    """MoE of FastGen-distilled single-segment students, sampled as a cascade.

    Unlike the teacher :class:`DenoisingMoEPredictor` — which runs the Heun/EDM
    ``edm_sampler`` over a continuous Karras grid — a bundle of distilled
    students is sampled with the **fastgen predict-x0-then-renoise cascade** over
    a boundary-aligned ``t_list``: each student predicts x0 only at the sigmas it
    was distilled against, then that x0 is re-noised down to the next (lower)
    segment's start sigma (the boundary handoff). This is the trajectory the
    students were trained for; running them through the teacher's continuous grid
    would query them at sigmas they never saw and would never place a node at the
    segment boundary.

    ``steps_per_range`` aligns with ``sigma_ranges`` (ascending) and sets each
    segment's step count, e.g. ``[2, 1]`` for a 2-step low-noise student and a
    1-step high-noise student over ``[(0.005, 200), (200, 2000)]``.
    """

    _SAMPLER_TYPE = "fastgen_cascade"

    def __init__(
        self,
        experts: list[DiffusionModel],
        sigma_ranges: list[tuple[float, float]],
        steps_per_range: list[int],
        expert_renames: list[dict[str, str] | None] | None = None,
    ) -> None:
        if len(steps_per_range) != len(experts):
            raise ValueError(
                "steps_per_range and experts must have the same length, got "
                f"{len(steps_per_range)} vs {len(experts)}."
            )
        if any(s < 1 for s in steps_per_range):
            raise ValueError(
                f"steps_per_range entries must be >= 1; got {steps_per_range}."
            )
        # The parent builds the sigma-dispatch module and stores sigma ranges;
        # a student bundle has no single EDM step count or churn, so we pass a
        # nominal (unused) step count and zero churn.
        super().__init__(
            experts=experts,
            sigma_ranges=sigma_ranges,
            num_diffusion_generation_steps=sum(steps_per_range),
            churn=0.0,
            expert_renames=expert_renames,
        )
        self._steps_per_range = list(steps_per_range)

    @torch.no_grad()
    def generate(
        self,
        coarse_data: TensorMapping,
        static_inputs: StaticInputs | None,
        n_samples: int = 1,
    ) -> tuple[TensorDict, torch.Tensor, list[torch.Tensor]]:
        inputs, latents = self._primary.prepare_generation_inputs(
            coarse_data, static_inputs, n_samples
        )
        t_list = boundary_aligned_t_list(
            self._sigma_ranges, self._steps_per_range, device=latents.device
        )
        generated_norm, latent_steps = fastgen_sampler(
            self._dispatch_module,
            latents,
            inputs,
            t_list=t_list,
        )
        generated, generated_norm = self._primary.postprocess_generated(
            generated_norm, coarse_data, n_samples
        )
        return generated, generated_norm, latent_steps

    def get_state(self) -> Mapping[str, Any]:
        return {
            "experts": [expert.get_state() for expert in self._experts],
            "sigma_ranges": [list(r) for r in self._sigma_ranges],
            "steps_per_range": list(self._steps_per_range),
            "expert_renames": self._expert_renames,
            "sampler_type": self._SAMPLER_TYPE,
        }

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> "DenoisingMoEStudentPredictor":
        expert_states = state["experts"]
        expert_renames = state.get("expert_renames") or [None] * len(expert_states)
        experts = [
            DiffusionModel.from_state(s, rename=r)
            for s, r in zip(expert_states, expert_renames, strict=True)
        ]
        sigma_ranges = [(float(lo), float(hi)) for lo, hi in state["sigma_ranges"]]
        return cls(
            experts=experts,
            sigma_ranges=sigma_ranges,
            steps_per_range=[int(s) for s in state["steps_per_range"]],
            expert_renames=list(expert_renames),
        )


@dataclasses.dataclass
class DenoisingMoEStudentConfig:
    """
    Assemble FastGen-distilled single-segment students into a cascade predictor.

    Sibling of :class:`DenoisingMoEConfig` for distilled students: replaces the
    teacher's single ``num_diffusion_generation_steps`` (a continuous EDM grid
    count) with per-segment ``steps_per_range``, and has no ``churn`` (the
    fastgen cascade is not the stochastic Heun sampler).

    Parameters:
        denoising_expert_configs: One entry per student (checkpoint + sigma
            range), listed in any order (sorted ascending by ``sigma_min``).
        steps_per_range: Fastgen step count per segment, aligned with the
            sorted ranges (ascending). E.g. ``[2, 1]`` = 2-step low-noise
            student, 1-step high-noise student.
    """

    denoising_expert_configs: list[DenoisingExpertCheckpointConfig]
    steps_per_range: list[int]

    def __post_init__(self) -> None:
        order = sorted(
            range(len(self.denoising_expert_configs)),
            key=lambda i: self.denoising_expert_configs[i].sigma_min,
        )
        self.denoising_expert_configs = [
            self.denoising_expert_configs[i] for i in order
        ]
        self.steps_per_range = [self.steps_per_range[i] for i in order]
        if len(self.steps_per_range) != len(self.denoising_expert_configs):
            raise ValueError(
                "steps_per_range and denoising_expert_configs must have the same "
                f"length, got {len(self.steps_per_range)} vs "
                f"{len(self.denoising_expert_configs)}."
            )

    def build(self) -> DenoisingMoEStudentPredictor:
        experts = [rc.checkpoint_config.build() for rc in self.denoising_expert_configs]
        _validate_experts_compatible(experts)
        sigma_ranges = [
            (rc.sigma_min, rc.sigma_max) for rc in self.denoising_expert_configs
        ]
        expert_renames = [
            rc.checkpoint_config.rename for rc in self.denoising_expert_configs
        ]
        return DenoisingMoEStudentPredictor(
            experts=experts,
            sigma_ranges=sigma_ranges,
            steps_per_range=self.steps_per_range,
            expert_renames=expert_renames,
        )

    @property
    def data_requirements(self) -> DataRequirements:
        return self.denoising_expert_configs[0].checkpoint_config.data_requirements
