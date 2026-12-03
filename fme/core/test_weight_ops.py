import copy

import numpy as np
import pytest
import torch
from torch import nn

from fme.core.weight_ops import ChannelNames, CopyWeightsConfig, overwrite_weights


class SimpleLinearModule(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = torch.nn.Linear(in_features, out_features)
        self.custom_param = torch.nn.Parameter(torch.randn(out_features))

    def forward(self, x):
        return self.linear(x) + self.custom_param


class NestedModule(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear1 = SimpleLinearModule(in_features, out_features)
        self.linear2 = SimpleLinearModule(out_features, in_features)
        self.custom_param = torch.nn.Parameter(torch.randn(5, 5))


@pytest.mark.parametrize(
    "from_module, to_module, expected_exception",
    [
        pytest.param(
            SimpleLinearModule(10, 10),
            SimpleLinearModule(10, 10),
            None,
            id="Matching sizes",
        ),
        pytest.param(
            SimpleLinearModule(10, 10),
            SimpleLinearModule(20, 10),
            None,
            id="to_module larger weights",
        ),
        pytest.param(
            SimpleLinearModule(20, 10),
            SimpleLinearModule(10, 10),
            ValueError,
            id="from_module larger weights",
        ),
        pytest.param(
            NestedModule(10, 20),
            NestedModule(10, 20),
            None,
            id="Complex modules matching sizes",
        ),
        pytest.param(
            NestedModule(10, 20),
            SimpleLinearModule(10, 20),
            ValueError,
            id="Nested modules, mismatched structure",
        ),
    ],
)
def test_overwrite_weights(from_module, to_module, expected_exception):
    if expected_exception:
        with pytest.raises(expected_exception):
            overwrite_weights(from_module.state_dict(), to_module)
    else:
        overwrite_weights(from_module.state_dict(), to_module)
        for from_param, to_param in zip(
            from_module.parameters(), to_module.parameters()
        ):
            if len(from_param.shape) == 1:
                assert torch.allclose(
                    from_param.data, to_param.data[: from_param.data.size(0)]
                )
            else:
                assert torch.allclose(
                    from_param.data,
                    to_param.data[: from_param.data.size(0), : from_param.data.size(1)],
                )


def test_overwrite_weights_exclude():
    from_module = NestedModule(10, 20)
    to_module = NestedModule(10, 20)
    overwrite_weights(
        from_module.state_dict(), to_module, exclude_parameters=["linear1.*"]
    )
    assert not torch.allclose(
        from_module.linear1.linear.weight, to_module.linear1.linear.weight
    )
    assert not torch.allclose(
        from_module.linear1.custom_param, to_module.linear1.custom_param
    )
    assert torch.allclose(
        from_module.linear2.linear.weight, to_module.linear2.linear.weight
    )
    assert torch.allclose(
        from_module.linear2.custom_param, to_module.linear2.custom_param
    )
    assert torch.allclose(from_module.custom_param, to_module.custom_param)


class NestedModule2(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(3, 3))


class NestedModule1(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(3, 3))
        self.nested = NestedModule2()


@pytest.mark.parametrize(
    "include, exclude, expected_applied, expected_error",
    [
        pytest.param(["*"], None, ["weight", "nested.weight"], None, id="include all"),
        pytest.param([], [], ["weight", "nested.weight"], None, id="exclude none"),
        pytest.param([], ["*"], [], None, id="exclude all"),
        pytest.param(["weight"], None, ["weight"], None, id="weight included"),
        pytest.param(
            ["weight"], ["nested.*"], [], ValueError, id="both include and exclude"
        ),
    ],
)
def test_apply_copy_weights_config(
    include: list[str],
    exclude: list[str] | None,
    expected_applied: list[str],
    expected_error: type[Exception] | None,
):
    source_model = NestedModule1()
    dest_model = NestedModule1()
    original_dest_model_state = dest_model.state_dict()

    if expected_error is not None:
        with pytest.raises(expected_error):
            config = CopyWeightsConfig(
                include=include,
                exclude=exclude,
            )
            config.apply([source_model.state_dict()], [dest_model])
    else:
        config = CopyWeightsConfig(
            include=include,
            exclude=exclude,
        )
        config.apply([source_model.state_dict()], [dest_model])

        for name, param in dest_model.named_parameters():
            if name in expected_applied:
                np.testing.assert_array_equal(
                    param.detach().cpu().numpy(),
                    source_model.state_dict()[name].detach().cpu().numpy(),
                )
            else:
                np.testing.assert_array_equal(
                    param.detach().cpu().numpy(),
                    original_dest_model_state[name].detach().cpu().numpy(),
                )


class _ChannelModule(nn.Module):
    """A module with input, hidden and output channel axes of given sizes."""

    def __init__(self, n_in: int, n_out: int, n_hidden: int = 5):
        super().__init__()
        self.encoder = nn.Conv2d(n_in, n_hidden, kernel_size=3, padding=1)
        self.decoder = nn.Conv2d(n_hidden, n_out, kernel_size=1)
        self.skip = nn.Conv2d(n_in, n_out, kernel_size=1, bias=False)

    def forward(self, x):
        return self.decoder(torch.relu(self.encoder(x))) + self.skip(x)


def test_overwrite_weights_by_channel_name_drops_channels():
    torch.manual_seed(0)
    from_channels = ChannelNames(
        in_names=["a", "b", "c", "f"], out_names=["a", "b", "c", "d"]
    )
    to_channels = ChannelNames(in_names=["a", "c", "f"], out_names=["c", "a"])
    from_module = _ChannelModule(4, 4)
    to_module = _ChannelModule(3, 2)
    overwrite_weights(
        from_module.state_dict(),
        to_module,
        from_channels=from_channels,
        to_channels=to_channels,
    )
    x = torch.randn(2, 4, 8, 16)
    x[:, 1] = 0.0  # the dropped input contributes nothing when it is zero
    expected = from_module(x)[:, [2, 0]]
    result = to_module(x[:, [0, 2, 3]])
    torch.testing.assert_close(result, expected)


def test_overwrite_weights_by_channel_name_keeps_init_of_new_channels():
    torch.manual_seed(0)
    from_channels = ChannelNames(in_names=["a", "b", "f"], out_names=["a", "b"])
    to_channels = ChannelNames(
        in_names=["new", "b", "a", "f"], out_names=["b", "new", "a"]
    )
    from_module = _ChannelModule(3, 2)
    to_module = _ChannelModule(4, 3)
    initial = copy.deepcopy(to_module.state_dict())
    overwrite_weights(
        from_module.state_dict(),
        to_module,
        from_channels=from_channels,
        to_channels=to_channels,
    )
    final = to_module.state_dict()
    from_state = from_module.state_dict()
    # shared channels are copied to their new positions
    torch.testing.assert_close(
        final["encoder.weight"][:, [2, 1, 3]], from_state["encoder.weight"]
    )
    torch.testing.assert_close(
        final["decoder.weight"][[2, 0]], from_state["decoder.weight"]
    )
    torch.testing.assert_close(
        final["decoder.bias"][[2, 0]], from_state["decoder.bias"]
    )
    torch.testing.assert_close(
        final["skip.weight"][[2, 0]][:, [2, 1, 3]], from_state["skip.weight"]
    )
    # channels only the built module has keep their initialization
    torch.testing.assert_close(
        final["encoder.weight"][:, 0], initial["encoder.weight"][:, 0]
    )
    torch.testing.assert_close(final["decoder.weight"][1], initial["decoder.weight"][1])
    torch.testing.assert_close(final["decoder.bias"][1], initial["decoder.bias"][1])
    torch.testing.assert_close(final["skip.weight"][1], initial["skip.weight"][1])
    torch.testing.assert_close(final["skip.weight"][:, 0], initial["skip.weight"][:, 0])


def test_overwrite_weights_identical_channel_names_matches_default():
    torch.manual_seed(0)
    names = ChannelNames(in_names=["a", "b"], out_names=["a", "b", "c"])
    from_module = _ChannelModule(2, 3)
    to_module = _ChannelModule(2, 3)
    overwrite_weights(
        from_module.state_dict(), to_module, from_channels=names, to_channels=names
    )
    for name, value in from_module.state_dict().items():
        torch.testing.assert_close(to_module.state_dict()[name], value)


def test_overwrite_weights_without_channel_names_cannot_drop_channels():
    with pytest.raises(ValueError, match="needs to be greater"):
        overwrite_weights(_ChannelModule(4, 4).state_dict(), _ChannelModule(3, 2))


def test_overwrite_weights_reordered_channel_names_raises():
    with pytest.raises(ValueError, match="same length"):
        overwrite_weights(
            _ChannelModule(2, 2).state_dict(),
            _ChannelModule(2, 2),
            from_channels=ChannelNames(in_names=["a", "b"], out_names=["a", "b"]),
            to_channels=ChannelNames(in_names=["b", "a"], out_names=["a", "b"]),
        )


def test_overwrite_weights_ambiguous_channel_axis_raises():
    # input and output lists have the same lengths in both modules but map
    # differently, so the axes of the skip weight cannot be told apart
    with pytest.raises(ValueError, match="both the input and the output"):
        overwrite_weights(
            _ChannelModule(3, 3).state_dict(),
            _ChannelModule(2, 2),
            from_channels=ChannelNames(
                in_names=["a", "b", "c"], out_names=["a", "b", "c"]
            ),
            to_channels=ChannelNames(in_names=["a", "b"], out_names=["b", "c"]),
        )


def test_overwrite_weights_requires_both_channel_names():
    with pytest.raises(ValueError, match="given together"):
        overwrite_weights(
            _ChannelModule(2, 2).state_dict(),
            _ChannelModule(2, 2),
            from_channels=ChannelNames(in_names=["a", "b"], out_names=["a", "b"]),
        )
