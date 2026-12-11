from torch import nn

_ADAMW_ONLY_ATTR = "_adamw_only"


def mark_adamw_only(module: nn.Module) -> None:
    """Mark a Linear/Conv module whose weight the Muon optimizer must update
    with AdamW instead.

    Use it for projections whose initialization Muon would undo, e.g.
    zero-initialized conditioning (FiLM) projections: Muon's first step has
    unit scale regardless of the gradient's size, so it moves them off zero.
    The mark is a module attribute, so it survives ``copy.deepcopy`` and
    pickling.
    """
    setattr(module, _ADAMW_ONLY_ATTR, True)


def is_adamw_only(module: nn.Module) -> bool:
    """Whether ``module`` was marked with :func:`mark_adamw_only`."""
    return getattr(module, _ADAMW_ONLY_ATTR, False)
