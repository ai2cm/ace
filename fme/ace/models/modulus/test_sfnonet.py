import os

import pytest
import torch

from fme.core.device import get_device
from fme.core.testing import validate_tensor

from .sfnonet import SphericalFourierNeuralOperatorNet

DIR = os.path.abspath(os.path.dirname(__file__))


def test_sfnonet_output_is_unchanged():
    torch.manual_seed(0)
    input_channels = 2
    output_channels = 3
    img_shape = (9, 18)
    n_samples = 4
    device = get_device()
    model = SphericalFourierNeuralOperatorNet(
        params=None,
        embed_dim=16,
        num_layers=2,
        img_shape=img_shape,
        in_chans=input_channels,
        out_chans=output_channels,
    ).to(device)
    # must initialize on CPU to get the same results on GPU
    x = torch.randn(n_samples, input_channels, *img_shape).to(device)
    with torch.no_grad():
        output = model(x)
    assert output.shape == (n_samples, output_channels, *img_shape)
    validate_tensor(
        output,
        os.path.join(DIR, "testdata/test_sfnonet_output_is_unchanged.pt"),
    )


@pytest.mark.parametrize("checkpointing", [1, 2, 3])
def test_checkpointing_gradients_match_uncheckpointed(checkpointing):
    torch.manual_seed(0)
    device = get_device()
    x = torch.randn(2, 2, 9, 18, device=device)
    outputs = []
    gradients = []
    for level in (0, checkpointing):
        torch.manual_seed(0)
        model = SphericalFourierNeuralOperatorNet(
            params=None,
            embed_dim=8,
            num_layers=2,
            img_shape=(9, 18),
            in_chans=2,
            out_chans=3,
            checkpointing=level,
        ).to(device)
        output = model(x)
        output.square().mean().backward()
        outputs.append(output.detach())
        gradients.append({name: param.grad for name, param in model.named_parameters()})

    torch.testing.assert_close(outputs[1], outputs[0])
    for name, reference in gradients[0].items():
        assert reference is not None, f"missing reference gradient for {name}"
        torch.testing.assert_close(
            gradients[1][name], reference, msg=f"gradient for {name}"
        )
