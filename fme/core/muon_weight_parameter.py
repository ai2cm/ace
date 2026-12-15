import copy
from typing import Any

import torch


class MuonWeightParameter(torch.nn.Parameter):
    """A weight the Muon optimizer updates as a batch of matrices.

    ``dims=(row_dims, col_dims)`` names the axes that form each matrix's rows
    and columns; every other axis indexes independent matrices (e.g. groups).
    Muon moves the batch axes first, then the row axes, then the column axes,
    and orthogonalizes each ``(prod(rows), prod(cols))`` matrix separately.
    For example, a weight of shape ``(out, groups, in)`` with
    ``dims=((0,), (2,))`` is ``groups`` matrices ``W[:, g, :]``, and a
    convolution kernel ``(out, in, k, k)`` with ``dims=((0,), (1, 2, 3))`` is
    one ``(out, in * k * k)`` matrix.

    Layers whose weight is not an ``nn.Linear``/``nn.Conv`` weight use this
    class to have Muon update it; other parameters of such layers go to
    AdamW. As an ``nn.Linear``/``nn.Conv`` weight, its dims replace the view
    Muon would infer from the layer. If its matrices are vectors, i.e. at
    least one of the two matrix dimensions (rows or cols) has length 1, the
    parameter goes to AdamW.

    The dims survive ``copy.deepcopy``, pickling, ``load_state_dict`` and
    ``Module.to``. Like any parameter, tensor operations on it return plain
    tensors.

    Args:
        data: The parameter's initial value, with at least 2 dimensions.
        dims: ``(row_dims, col_dims)``, two non-empty, disjoint tuples of
            axes of ``data`` (negative axes count from the end).
        requires_grad: Whether the parameter requires a gradient.
    """

    row_dims: tuple[int, ...]
    col_dims: tuple[int, ...]

    def __new__(
        cls,
        data: torch.Tensor,
        *,
        dims: tuple[tuple[int, ...], tuple[int, ...]],
        requires_grad: bool = True,
    ):
        if data.ndim < 2:
            raise ValueError(
                "A MuonWeightParameter must have at least 2 dimensions, got "
                f"shape {tuple(data.shape)}."
            )
        row_dims, col_dims = (_normalize_dims(d, data.ndim) for d in dims)
        if len(row_dims) == 0 or len(col_dims) == 0:
            raise ValueError(f"Row and column dims must be non-empty, got {dims}.")
        if len(set(row_dims + col_dims)) != len(row_dims) + len(col_dims):
            raise ValueError(f"Row and column dims must be distinct axes, got {dims}.")
        param = super().__new__(cls, data, requires_grad)
        param.row_dims = row_dims
        param.col_dims = col_dims
        return param

    def __deepcopy__(self, memo: dict[int, Any]) -> "MuonWeightParameter":
        if id(self) in memo:
            return memo[id(self)]
        result = type(self)(
            self.data.clone(memory_format=torch.preserve_format),
            dims=(self.row_dims, self.col_dims),
            requires_grad=self.requires_grad,
        )
        memo[id(self)] = result
        for key, value in self.__dict__.items():
            setattr(result, key, copy.deepcopy(value, memo))
        return result

    def __reduce_ex__(self, protocol):
        return (
            _rebuild_muon_weight_parameter,
            (self.data, self.requires_grad, self.__dict__),
        )

    def __repr__(self) -> str:
        return (
            f"MuonWeightParameter(dims=({self.row_dims}, {self.col_dims})) "
            f"containing:\n{self.data!r}"
        )


def _normalize_dims(dims: tuple[int, ...], ndim: int) -> tuple[int, ...]:
    for dim in dims:
        if not -ndim <= dim < ndim:
            raise ValueError(f"dim {dim} is out of range for {ndim} dimensions.")
    return tuple(dim % ndim for dim in dims)


def _rebuild_muon_weight_parameter(
    data: torch.Tensor, requires_grad: bool, state: dict[str, Any]
) -> MuonWeightParameter:
    param = MuonWeightParameter(
        data,
        dims=(state["row_dims"], state["col_dims"]),
        requires_grad=requires_grad,
    )
    param.__dict__.update(state)
    return param
