import dataclasses
import logging
from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from .wildcard import apply_by_exclude, apply_by_include, wildcard_match


@dataclasses.dataclass
class CopyWeightsConfig:
    """
    Configuration for copying weights from a base model to a target model.

    Used during training to overwrite weights after every batch of data,
    to have the effect of "freezing" the overwritten weights. When the
    target parameters have longer dimensions than the base model, only
    the initial slice is overwritten.

    This is used to achieve an effect of freezing model parameters that
    can freeze a subset of each weight that comes from a smaller base weight.
    This is less efficient than true parameter freezing, but layer
    freezing is all-or-nothing for each parameter.

    Parameters:
        include: list of wildcard patterns to overwrite, if given then
            only these parameters are overwritten
        exclude: list of wildcard patterns to exclude from overwriting,
            if given then all parameters except these are overwritten.
            Cannot be given together with `include`.
    """

    include: list[str] = dataclasses.field(default_factory=list)
    exclude: list[str] | None = None

    def __post_init__(self):
        if len(self.include) > 0 and self.exclude is not None:
            raise ValueError(
                "Cannot provide both include and exclude lists " "for CopyWeightsConfig"
            )

    @torch.no_grad()
    def apply(self, weights: list[Mapping[str, Any]], modules: list[nn.Module]):
        """
        Apply base weights to modules according to the include/exclude lists
        of this instance.

        In order to "freeze" the weights during training, this must be called after
        each time the weights are updated in the training loop.

        Args:
            weights: list of base weights to apply
            modules: list of modules to apply the weights to
        """
        if len(modules) > 1:
            # We can support multiple modules by having this configuration take a list
            # of include/exclude for each module. Not implemented right now because it
            # is not needed, and would make the configuration more confusing for the
            # single-module case (especially when it's only ever single-module).
            raise NotImplementedError("only one module currently supported")
        if len(modules) != len(weights):
            raise ValueError("number of modules and weights must match")
        module = modules[0]
        weight = weights[0]

        def func(module, name):
            overwrite_weight_initial_slice(module, name, weight[name])

        if len(self.include) > 0:
            logging.info("applying freeze to parameters by include")
            apply_by_include(module, func, self.include)
        elif self.exclude is not None:
            logging.info("applying freeze to parameters by exclude")
            apply_by_exclude(module, func, self.exclude)
        return module


def strip_leading_module(state_dict: Mapping[str, Any]) -> Mapping[str, Any]:
    """
    Remove the leading "module." from the keys of a state dict.

    This is necessary because SingleModuleStepper wraps the module in either
    a DistributedDataParallel layer or DummyWrapper layer, which adds a leading
    "module." to the keys of the state dict.
    """
    return {
        k[len("module.") :] if k.startswith("module.") else k: v
        for k, v in state_dict.items()
    }


@dataclasses.dataclass
class ChannelNames:
    """
    Names of the channels a module reads and writes, in channel order.

    Parameters:
        in_names: name of each input channel of the module.
        out_names: name of each output channel of the module.
    """

    in_names: list[str]
    out_names: list[str]

    def __post_init__(self):
        for label, names in (
            ("in_names", self.in_names),
            ("out_names", self.out_names),
        ):
            if len(set(names)) != len(names):
                raise ValueError(f"ChannelNames {label} has duplicates: {names}")


@dataclasses.dataclass
class _ChannelMap:
    """Where the channels shared by two name lists sit in each list."""

    label: str
    from_size: int
    to_size: int
    from_index: list[int]
    to_index: list[int]

    def matches(self, from_size: int, to_size: int) -> bool:
        return from_size == self.from_size and to_size == self.to_size


def _get_channel_map(
    label: str, from_names: list[str], to_names: list[str]
) -> _ChannelMap | None:
    """
    Build the map between two channel name lists, or None if they are identical.

    Lists of the same length that differ cannot be told apart from the shapes
    of the parameters alone, so they raise an exception.
    """
    if list(from_names) == list(to_names):
        return None
    if len(from_names) == len(to_names):
        raise ValueError(
            f"The {label} channel names of the loaded and built modules differ "
            "but have the same length, so the parameter axes they index cannot "
            "be identified. Loaded: "
            f"{from_names}, built: {to_names}."
        )
    shared = [name for name in to_names if name in from_names]
    if len(shared) == 0:
        raise ValueError(
            f"The loaded and built modules share no {label} channel names. "
            f"Loaded: {from_names}, built: {to_names}."
        )
    return _ChannelMap(
        label=label,
        from_size=len(from_names),
        to_size=len(to_names),
        from_index=[from_names.index(name) for name in shared],
        to_index=[to_names.index(name) for name in shared],
    )


def _get_channel_maps(
    from_channels: ChannelNames, to_channels: ChannelNames
) -> list[_ChannelMap]:
    maps = [
        _get_channel_map("input", from_channels.in_names, to_channels.in_names),
        _get_channel_map("output", from_channels.out_names, to_channels.out_names),
    ]
    return [m for m in maps if m is not None]


def overwrite_weights(
    from_state: Mapping[str, Any],
    to_module: torch.nn.Module,
    exclude_parameters: list[str] | None = None,
    from_channels: ChannelNames | None = None,
    to_channels: ChannelNames | None = None,
):
    """
    Overwrite the weights in to_module with the weights in from_state.

    If channel names are given for both modules, parameter axes that index
    the input or output channels are matched by channel name instead of by
    position. Such an axis is recognized by having the length of the loaded
    module's channel list in from_state and the length of the built module's
    channel list in to_module, where the two lists differ. Channels of
    from_state that to_module does not have are dropped, and channels of
    to_module that from_state does not have keep their existing values. This
    allows a module to be initialized from one trained with more, fewer or
    differently ordered variables, keeping the weights of every shared variable.

    When an axis is larger in to_module than in from_state, only the initial
    slice is overwritten. For example, if the from module has a parameter `a`
    of shape [10, 10], and the to module has a parameter `a` of shape [20, 10],
    then only the first 10 rows of `a` will be overwritten.

    If an axis is larger in from_state than in to_module, an exception is raised.

    Args:
        from_state: module state dict containing weights to be copied
        to_module: module whose weights will be overwritten
        exclude_parameters: list of parameter names to exclude from the loaded
            weights. Wildcards can be used, e.g. "decoder.*.weight".
        from_channels: names of the input and output channels of the module
            that from_state was taken from.
        to_channels: names of the input and output channels of to_module.
    """
    if exclude_parameters is None:
        exclude_parameters = []
    if (from_channels is None) != (to_channels is None):
        raise ValueError(
            "from_channels and to_channels must be given together, got "
            f"from_channels={from_channels} and to_channels={to_channels}"
        )
    if from_channels is not None and to_channels is not None:
        channel_maps = _get_channel_maps(from_channels, to_channels)
    else:
        channel_maps = []
    from_names = set(from_state.keys())
    to_names = set(to_module.state_dict().keys())
    if not from_names.issubset(to_names):
        missing_parameters = from_names - to_names
        raise ValueError(
            f"Dest module is missing parameters {missing_parameters}, "
            "which is not allowed"
        )
    for name in from_names:
        if any(wildcard_match(pattern, name) for pattern in exclude_parameters):
            continue
        from_param = from_state[name]
        try:
            overwrite_weight_initial_slice(
                to_module, name, from_param, channel_maps=channel_maps
            )
        except AttributeError:  # if state is not a parameter
            pass


def _get_axis_channel_map(
    name: str, from_size: int, to_size: int, channel_maps: list[_ChannelMap]
) -> _ChannelMap | None:
    matching = [m for m in channel_maps if m.matches(from_size, to_size)]
    if len(matching) == 0:
        return None
    first = matching[0]
    for other in matching[1:]:
        if other.from_index != first.from_index or other.to_index != first.to_index:
            raise ValueError(
                f"Parameter {name} has an axis of length {from_size} in the "
                f"loaded weights and {to_size} in the built module, which "
                "matches both the input and the output channels, and these "
                "map differently by name."
            )
    return first


def overwrite_weight_initial_slice(
    module, name, from_param, channel_maps: list[_ChannelMap] | None = None
):
    """
    Overwrite the initial slice of a parameter in module with from_param.

    If channel_maps are given, an axis whose lengths in from_param and in the
    module's parameter equal the two lengths of a map is instead overwritten
    by channel, as described in `overwrite_weights`.

    When an axis is larger in the module's param than in from_param,
    only the initial slice is overwritten. For example, if the from module
    has a parameter `a` of shape [10, 10], and the to module has a parameter
    `a` of shape [20, 10], then only the first 10 rows of `a` will be overwritten.

    If an axis is larger in from_param, an exception is raised.

    Args:
        module: module whose parameter will be overwritten
        name: name of the parameter to be overwritten
        from_param: parameter to overwrite with
        channel_maps: maps between the channels of the loaded and built
            modules, for axes to be overwritten by channel name
    """
    try:
        to_param = module.get_parameter(name)
    except AttributeError:
        if name == "device_buffer" or name == "module.device_buffer":
            return  # ignore device buffer, used for GPU operations
        raise
    if len(from_param.shape) != len(to_param.shape):
        raise ValueError(
            f"Dest parameter {name} has "
            f"{len(to_param.shape.shape)} "
            "dimensions which needs to be equal to the loaded "
            f"parameter dimension {len(from_param.shape)}"
        )
    from_data = from_param.data
    to_indices: list[torch.Tensor] = []
    n_dims = len(to_param.shape)
    for axis, (from_size, to_size) in enumerate(zip(from_param.shape, to_param.shape)):
        channel_map = _get_axis_channel_map(
            name, from_size, to_size, channel_maps or []
        )
        if channel_map is not None:
            from_data = from_data.index_select(
                axis,
                torch.as_tensor(channel_map.from_index, device=from_data.device),
            )
            to_index = torch.as_tensor(channel_map.to_index)
        elif from_size > to_size:
            raise ValueError(
                f"Dest parameter {name} has size {to_size} along one of its "
                "dimensions which needs to be greater than loaded "
                f"parameter size {from_size}"
            )
        else:
            to_index = torch.arange(from_size)
        # open-mesh index, so that the indices of all axes are combined
        shape = [1] * n_dims
        shape[axis] = -1
        to_indices.append(to_index.to(to_param.device).view(shape))
    with torch.no_grad():
        new_param_data = to_param.data.clone()
        if n_dims == 0:
            new_param_data[...] = from_data
        else:
            new_param_data[tuple(to_indices)] = from_data.to(new_param_data.device)
        _set_nested_parameter(module, name, new_param_data)


def _set_nested_parameter(module, param_name, new_param):
    *path, name = param_name.split(".")
    for p in path:
        module = getattr(module, p)
    getattr(module, name)[:] = new_param
