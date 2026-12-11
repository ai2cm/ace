from torch import nn

_MUON_WEIGHT_ATTR = "_muon_weight"


def mark_muon_weight(module: nn.Module) -> None:
    """Mark a custom layer whose ``weight`` the Muon optimizer updates.

    Muon updates the weights of ``nn.Linear``, ``nn.Conv*`` and
    ``nn.ConvTranspose*`` modules; use this for other layers whose
    ``weight`` (shape ``(out, ...)``) acts like an ``nn.Linear`` or ungrouped
    ``nn.Conv`` weight. Muon flattens it to ``(out, -1)``. The mark is a
    module attribute, so it survives ``copy.deepcopy`` and pickling.
    """
    setattr(module, _MUON_WEIGHT_ATTR, True)


def is_muon_weight(module: nn.Module) -> bool:
    """Whether ``module`` was marked with :func:`mark_muon_weight`."""
    return getattr(module, _MUON_WEIGHT_ATTR, False)
