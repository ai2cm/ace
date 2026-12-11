"""Stepper-level tests of a model carrying relative humidity as a prognostic
at some levels, with specific total water there derived inside the step
(``SingleModuleStepConfig.derived_outputs.q_from_rh``).
"""

import cftime
import pytest
import torch
import xarray as xr

from fme.ace.data_loading.batch_data import BatchData
from fme.ace.stepper.single_module import Stepper, StepperConfig, TrainStepperConfig
from fme.core.atmosphere_data import AtmosphereData
from fme.core.loss import StepLossConfig
from fme.core.optimization import NullOptimization
from fme.core.step import StepSelector
from fme.core.step.test_derived_outputs import (
    FULL_CORRECTOR,
    IMG_SHAPE,
    N_LAYERS,
    _config,
    _dataset_info,
    _physical_data,
    _q_from_rh,
    _vertical_coordinate,
)

N_SAMPLES = 2


def _batch_data(names, n_timesteps: int) -> BatchData:
    data = {
        name: torch.stack(
            [_physical_data([name], N_SAMPLES)[name] for _ in range(n_timesteps)],
            dim=1,
        ).cpu()
        for name in names
    }
    time = xr.DataArray(
        [
            [
                cftime.DatetimeProlepticGregorian(2000, 1, 1 + i // 4, 6 * (i % 4))
                for i in range(n_timesteps)
            ]
            for _ in range(N_SAMPLES)
        ],
        dims=["sample", "time"],
    )
    return BatchData.new_on_cpu(data=data, time=time, labels=None).to_device()


@pytest.mark.parametrize("rh_levels", [[0], list(range(N_LAYERS))])
def test_train_and_predict_with_q_from_rh(rh_levels: list[int]):
    torch.manual_seed(0)
    n_forward_steps = 2
    step_config = _config(rh_levels, corrector=FULL_CORRECTOR)
    stepper_config = StepperConfig(
        step=StepSelector(type="single_module", config=step_config.get_state())
    )
    stepper = TrainStepperConfig(loss=StepLossConfig(type="MSE")).get_train_stepper(
        stepper_config, _dataset_info()
    )
    derived = [f"specific_total_water_{k}" for k in rh_levels]
    assert set(derived).isdisjoint(stepper.loss_names)
    names = set(stepper_config.all_names)
    assert set(derived) <= names  # loaded as targets for the diagnostics
    data = _batch_data(sorted(names), n_forward_steps + 1)

    stepped = stepper.train_on_batch(
        data=data,
        optimization=NullOptimization(),
        compute_derived_variables=True,
    )
    assert torch.isfinite(stepped.metrics["loss"])
    for name in derived:
        assert name in stepped.gen_data
    twp = stepped.gen_data["total_water_path"]
    assert torch.isfinite(twp[:, :, 1:]).all()

    initial_condition = data.get_start(
        stepper._stepper.prognostic_names, stepper.n_ic_timesteps
    )
    with torch.no_grad():
        prediction, final_state = stepper._stepper.predict(
            initial_condition, data, compute_derived_variables=True
        )
    assert torch.isfinite(prediction.data["total_water_path"]).all()
    for k in rh_levels:
        # the derived diagnostic agrees with the written-back prognostic RH
        torch.testing.assert_close(
            prediction.data[f"specific_total_water_{k}"],
            _q_from_rh(prediction.data, k),
        )
    final = final_state.as_batch_data().data
    assert set(derived).isdisjoint(final)
    # the prognostic RH is the one the derived q was consistent with
    rh_name = f"relative_humidity_{rh_levels[0]}"
    assert torch.equal(final[rh_name][:, -1], prediction.data[rh_name][:, -1])
    # total water path of the prediction is computable without the stacker
    # tripping over the mixed RH/q prognostic set
    AtmosphereData(
        {k: v[:, -1] for k, v in prediction.data.items()}, _vertical_coordinate()
    ).total_water_path


def test_stepper_state_round_trip_with_q_from_rh():
    torch.manual_seed(0)
    step_config = _config([0])
    stepper_config = StepperConfig(
        step=StepSelector(type="single_module", config=step_config.get_state())
    )
    stepper = stepper_config.get_stepper(_dataset_info())
    state = stepper.get_state()
    loaded = Stepper.from_state(state)
    assert loaded.out_names == stepper.out_names
    assert loaded.loss_names == stepper.loss_names
    names = sorted(stepper_config.all_names)
    data = _batch_data(names, 2)
    ic = data.get_start(stepper.prognostic_names, stepper.n_ic_timesteps)
    expected, _ = stepper.predict(ic, data)
    result, _ = loaded.predict(ic, data)
    for name in expected.data:
        torch.testing.assert_close(result.data[name], expected.data[name])
    assert IMG_SHAPE == tuple(result.data["specific_total_water_0"].shape[-2:])
