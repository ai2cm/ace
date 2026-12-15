import copy

import pytest

from fme.ace.models.makani_fcn3.mpu import layers
from fme.core.muon_weight_parameter import MuonWeightParameter
from fme.core.optimization import _muon_weight_groups, _split_muon_parameters


@pytest.mark.parametrize(
    "input_format, dims",
    [("nchw", ((0,), (1, 2, 3))), ("traditional", ((0,), (1,)))],
)
def test_distributed_matmul_weight_goes_to_muon(input_format: str, dims):
    """A DistributedMatmul weight is one Muon matrix and keeps its
    model-parallel attributes."""
    matmul = layers.DistributedMatmul(4, 6, input_format=input_format)
    for weight in (matmul.weight, copy.deepcopy(matmul).weight):
        assert isinstance(weight, MuonWeightParameter)
        assert (weight.row_dims, weight.col_dims) == dims
        assert weight.sharded_dims_mp[:2] == ["fout", "fin"]
    if input_format == "nchw":
        assert matmul.weight.is_shared_mp == ["spatial"]
    muon, _, _ = _split_muon_parameters(
        matmul.named_parameters(), (), _muon_weight_groups([matmul])
    )
    assert [id(p) for p in muon] == [id(matmul.weight)]


@pytest.mark.parametrize("sharded", ["fin", "fout"])
def test_sharded_distributed_matmul_raises(monkeypatch, sharded: str):
    """Muon would orthogonalize each shard of a sharded weight separately."""
    monkeypatch.setattr(
        layers.comm, "get_size", lambda name: 2 if name == sharded else 1
    )
    with pytest.raises(NotImplementedError, match="orthogonalized per shard"):
        layers.DistributedMatmul(4, 6)
