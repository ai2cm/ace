import copy
from typing import Any

import torch


class GroupedWeightParameter(torch.nn.Parameter):
    """A grouped layer's weight, which the Muon optimizer updates.

    Axis 0 indexes output channels in ``groups`` contiguous blocks, and each
    block acts only on its own group's inputs, as in a grouped convolution
    with weight shape ``(out_channels, in_channels // groups, ...)``. Muon
    orthogonalizes each block's ``(out_channels // groups, -1)`` matrix
    separately; with ``groups=1`` this is the usual ``(out_channels, -1)``
    flattening.

    Layers whose weight is not an ``nn.Linear``/``nn.Conv`` weight use this
    class to have Muon update it; other weights of such layers go to AdamW.

    The grouping survives ``copy.deepcopy`` and pickling. Like any parameter,
    tensor operations on it return plain tensors.

    Args:
        data: The parameter's initial value, with at least 2 dimensions.
        groups: Number of output-channel blocks; must divide ``data.shape[0]``.
        requires_grad: Whether the parameter requires a gradient.
    """

    groups: int

    def __new__(
        cls,
        data: torch.Tensor,
        *,
        groups: int = 1,
        requires_grad: bool = True,
    ):
        if data.ndim < 2:
            raise ValueError(
                "A GroupedWeightParameter must have at least 2 dimensions, got "
                f"shape {tuple(data.shape)}."
            )
        if groups < 1 or data.shape[0] % groups != 0:
            raise ValueError(
                f"groups={groups} must be positive and divide the output "
                f"dimension of shape {tuple(data.shape)}."
            )
        param = super().__new__(cls, data, requires_grad)
        param.groups = groups
        return param

    def __deepcopy__(self, memo: dict[int, Any]) -> "GroupedWeightParameter":
        if id(self) in memo:
            return memo[id(self)]
        result = type(self)(
            self.data.clone(memory_format=torch.preserve_format),
            groups=self.groups,
            requires_grad=self.requires_grad,
        )
        memo[id(self)] = result
        for key, value in self.__dict__.items():
            setattr(result, key, copy.deepcopy(value, memo))
        return result

    def __reduce_ex__(self, protocol):
        return (
            _rebuild_grouped_weight_parameter,
            (self.data, self.requires_grad, self.__dict__),
        )

    def __repr__(self) -> str:
        return (
            f"GroupedWeightParameter(groups={self.groups}) containing:\n"
            f"{self.data!r}"
        )


def _rebuild_grouped_weight_parameter(
    data: torch.Tensor, requires_grad: bool, state: dict[str, Any]
) -> GroupedWeightParameter:
    param = GroupedWeightParameter(
        data, groups=state["groups"], requires_grad=requires_grad
    )
    param.__dict__.update(state)
    return param
