import datetime
import warnings

import cftime
import numpy as np
import numpy.typing as npt
import pytest
import torch
import xarray as xr
import yaml
from netCDF4 import Dataset
from xarray.coding.times import CFDatetimeCoder

from fme.ace.data_loading.batch_data import PairedData
from fme.ace.inference.data_writer.dataset_metadata import DatasetMetadata
from fme.ace.inference.data_writer.file_writer import FileWriterConfig
from fme.ace.inference.data_writer.main import DataWriterConfig
from fme.ace.inference.data_writer.raw import get_batch_lead_time_microseconds
from fme.ace.inference.data_writer.time_coarsen import TimeCoarsenConfig
from fme.ace.inference.data_writer.zarr import ZarrWriterConfig
from fme.core import dacite
from fme.core.dataset.data_typing import VariableMetadata
from fme.core.device import get_device
from fme.core.labels import BatchLabels
from fme.core.timing import GlobalTimer
from fme.core.typing_ import TensorMapping

CALENDAR_CFTIME = {
    "julian": cftime.DatetimeJulian,
    "proleptic_gregorian": cftime.DatetimeProlepticGregorian,
    "noleap": cftime.DatetimeNoLeap,
}

SECONDS_PER_HOUR = 3600
MICROSECONDS_PER_SECOND = 1_000_000
TIMESTEP = datetime.timedelta(hours=6)


def get_initial_condition_times(
    batch_start_time: tuple[int, int, int, int, int, int],
    calendar: str,
    n_initial_conditions: int,
    separation_timedelta: datetime.timedelta = datetime.timedelta(hours=0),
    model_timestep: datetime.timedelta = TIMESTEP,
) -> npt.NDArray[cftime.datetime]:
    """Generate an array of initial condition times.

    Args:
        batch_start_time: The start time of the first batch as a tuple of
            year, month, day, hour, minute, second. The calendar is specified by
            the calendar parameter. The first initial condition time will be the
            batch_start_time minus the model timestep.
        calendar: The calendar to use.
        n_initial_conditions: The number of initial condition times to generate.
        separation_timedelta: The time between initial condition times.
        model_timestep: The timestep of the model.

    Returns:
        An array of initial condition times.
    """
    base_datetime = CALENDAR_CFTIME[calendar](*batch_start_time)
    initial_condition_times = []
    for i in range(n_initial_conditions):
        time = base_datetime + separation_timedelta * i - model_timestep
        initial_condition_times.append(time)
    return np.array(initial_condition_times)


@pytest.mark.filterwarnings("ignore:.*enabled in DataWriterConfig:FutureWarning")
def test_data_writer_config_save_names():
    variable_names = ["temp", "humidity"]
    kwargs = dict(save_prediction_files=False, save_monthly_files=False)
    for save_writer in ["save_prediction_files", "save_monthly_files"]:
        kwargs_copy = kwargs.copy()
        kwargs_copy.update({save_writer: True})
        DataWriterConfig(names=variable_names, **kwargs_copy)  # type: ignore


def get_paired_data(
    prediction: TensorMapping, reference: TensorMapping, time: xr.DataArray
) -> PairedData:
    for k in prediction:
        n_samples = prediction[k].shape[0]
        break
    else:
        raise ValueError("No prediction variables found")
    return PairedData(
        prediction=prediction,
        reference=reference,
        labels=BatchLabels.new_from_set(
            set(), n_samples=n_samples, device=get_device()
        ),
        time=time,
    )


@pytest.mark.filterwarnings("ignore:.*enabled in DataWriterConfig:FutureWarning")
class TestDataWriter:
    @pytest.fixture(params=["julian", "proleptic_gregorian", "noleap"])
    def calendar(self, request):
        """
        These are the calendars for the datasets we tend to use: 'julian'
        for FV3GFS, 'noleap' for E3SM, and 'proleptic_gregorian' for generic
        datetimes in testing.

        Check that output datasets written with each calendar for their
        time coordinate re-load correctly.
        """
        return request.param

    def get_batch_time(
        self,
        start_time,
        end_time,
        freq,
        n_initial_conditions,
        calendar="julian",
        ic_timedelta: datetime.timedelta = datetime.timedelta(hours=0),
    ):
        datetime_class = CALENDAR_CFTIME[calendar]
        start_time = datetime_class(*start_time)
        end_time = datetime_class(*end_time)
        batch_time = xr.DataArray(
            xr.date_range(
                start_time,
                end_time,
                freq=freq,
                calendar=calendar,
                use_cftime=True,
            ).values,
            dims="time",
        )
        return xr.concat(
            [batch_time + ic_timedelta * i for i in range(n_initial_conditions)],
            dim="sample",
        )

    @pytest.fixture
    def sample_metadata(self):
        return {
            "temp": VariableMetadata(units="K", long_name="Temperature"),
            "humidity": VariableMetadata(units="%", long_name="Relative Humidity"),
        }

    @pytest.fixture
    def sample_target_data(self, request):
        shape = request.param
        data = {
            # sample, time, *horizontal_dims
            "temp": torch.rand(shape),
            "humidity": torch.rand(shape),  # input-only variable
            "pressure": torch.rand(
                shape
            ),  # Extra variable for which there's no metadata
            "precipitation": torch.rand(shape),  # optionally saved
        }
        return data

    @pytest.fixture
    def sample_prediction_data(self, request):
        shape = request.param
        data = {
            # sample, time, lat, lon
            "temp": torch.rand(shape),
            "pressure": torch.rand(
                shape
            ),  # Extra variable for which there's no metadata
            "precipitation": torch.rand(shape),  # optionally saved
        }
        return data

    @pytest.fixture
    def coords(self, request):
        return request.param

    @pytest.mark.parametrize(
        "sample_target_data, sample_prediction_data, coords",
        [
            pytest.param(
                (2, 3, 4, 5),
                (2, 3, 4, 5),
                {"lat": np.arange(4), "lon": np.arange(5)},
                id="LatLon",
            ),
            pytest.param(
                (2, 3, 6, 4, 5),
                (2, 3, 6, 4, 5),
                {"face": np.arange(6), "height": np.arange(4), "width": np.arange(5)},
                id="HEALPix",
            ),
        ],
        indirect=True,
    )
    def test_append_batch(
        self,
        sample_metadata,
        sample_target_data,
        sample_prediction_data,
        tmp_path,
        calendar,
        coords,
    ):
        n_initial_conditions = 2
        start_time = (2020, 1, 1, 0, 0, 0)
        initial_condition_times = get_initial_condition_times(
            start_time, calendar, n_initial_conditions
        )
        n_timesteps = 6
        writer = DataWriterConfig(
            save_prediction_files=True,
            save_monthly_files=True,
            names=None,
        ).build_paired(
            experiment_dir=str(tmp_path),
            initial_condition_times=initial_condition_times,
            n_timesteps=n_timesteps,
            timestep=TIMESTEP,
            variable_metadata=sample_metadata,
            coords=coords,
            dataset_metadata=DatasetMetadata(source={"inference_version": "1.0"}),
        )
        end_time = (2020, 1, 1, 12, 0, 0)
        batch_time = self.get_batch_time(
            start_time=start_time,
            end_time=end_time,
            freq="6h",
            n_initial_conditions=n_initial_conditions,
            calendar=calendar,
        )
        writer.append_batch(
            batch=get_paired_data(
                prediction=sample_prediction_data,
                reference=sample_target_data,
                time=batch_time,
            ),
        )
        start_time_2 = (2020, 1, 1, 18, 0, 0)
        end_time_2 = (2020, 1, 2, 6, 0, 0)
        batch_time = self.get_batch_time(
            start_time=start_time_2,
            end_time=end_time_2,
            freq="6h",
            n_initial_conditions=n_initial_conditions,
            calendar=calendar,
        )
        writer.append_batch(
            batch=get_paired_data(
                prediction=sample_prediction_data,
                reference=sample_target_data,
                time=batch_time,
            ),
        )
        writer.finalize()

        # Open the file and check the data
        dataset = Dataset(tmp_path / "autoregressive_predictions.nc", "r")
        assert dataset["time"].units == "microseconds"
        assert dataset["init_time"].units == "microseconds since 1970-01-01"
        assert dataset["init_time"].calendar == calendar
        assert "source.inference_version" in dataset.ncattrs()
        assert dataset.getncattr("source.inference_version") == "1.0"
        assert dataset.getncattr("title") == "ACE autoregressive predictions data file"
        horizontal_shape = (4, 5) if "lat" in coords else (6, 4, 5)
        for var_name in set(sample_prediction_data.keys()):
            var_data = dataset.variables[var_name][:]
            assert var_data.shape == (
                n_initial_conditions,
                n_timesteps,
                *horizontal_shape,
            )
            assert not np.isnan(var_data).any(), "unexpected NaNs in prediction data"
            if var_name in sample_metadata:
                assert (
                    dataset.variables[var_name].units == sample_metadata[var_name].units
                )
                assert (
                    dataset.variables[var_name].long_name
                    == sample_metadata[var_name].long_name
                )
            else:
                assert not hasattr(dataset.variables[var_name], "units")
                assert not hasattr(dataset.variables[var_name], "long_name")

        dataset.close()

        # Open the target output file and do smaller set of checks
        dataset = Dataset(tmp_path / "autoregressive_target.nc", "r")
        coord_names = {"time", "init_time", "valid_time", *set(coords)}
        assert set(dataset.variables) == set(sample_target_data) | coord_names
        assert "source.inference_version" in dataset.ncattrs()
        assert dataset.getncattr("source.inference_version") == "1.0"
        assert dataset.getncattr("title") == "ACE autoregressive target data file"

        # Open the file again with xarray and check the time coordinates,
        # since the values opened this way depend on calendar/units
        with xr.open_dataset(
            tmp_path / "autoregressive_predictions.nc",
            decode_times=CFDatetimeCoder(use_cftime=True),
            decode_timedelta=False,  # prefer handling lead times in ints not timedelta
        ) as ds:
            expected_lead_times = xr.DataArray(
                [
                    MICROSECONDS_PER_SECOND * SECONDS_PER_HOUR * i
                    for i in np.arange(6, 37, 6)
                ],
                dims="time",
            ).assign_coords(
                {
                    "time": [
                        MICROSECONDS_PER_SECOND * SECONDS_PER_HOUR * i
                        for i in np.arange(6, 37, 6)
                    ]
                }
            )
            xr.testing.assert_equal(ds["time"], expected_lead_times)
            expected_init_times = xr.DataArray(
                initial_condition_times,
                dims=["sample"],
            )
            expected_init_times = expected_init_times.assign_coords(
                {"init_time": expected_init_times}
            )
            xr.testing.assert_equal(ds["init_time"], expected_init_times)
            for var_name in set(sample_prediction_data.keys()):
                assert "valid_time" in ds[var_name].coords
                assert "init_time" in ds[var_name].coords

        with xr.open_dataset(
            tmp_path / "monthly_mean_predictions.nc", decode_timedelta=False
        ) as ds:
            assert ds.counts.sum() == n_initial_conditions * n_timesteps
            assert np.sum(np.isnan(ds["precipitation"])) == 0
            assert np.sum(np.isnan(ds["temp"])) == 0
            assert np.sum(np.isnan(ds["pressure"])) == 0
            assert np.all(ds.init_time.dt.year.values > 0)
            assert np.all(ds.init_time.dt.year.values >= 0)
            assert np.all(ds.valid_time.dt.month.values >= 0)
            assert ds.attrs["title"] == "ACE monthly mean predictions data file"
            assert ds.attrs["source.inference_version"] == "1.0"

    @pytest.mark.parametrize(
        "sample_target_data, sample_prediction_data",
        [pytest.param((2, 3, 4, 5), (2, 3, 4, 5), id="LatLon")],
        indirect=True,
    )
    @pytest.mark.parametrize(
        ["save_names"],
        [
            pytest.param(None, id="None"),
            pytest.param(["temp", "humidity", "pressure"], id="subset"),
            pytest.param(["temp", "missing_var"], id="missing_var"),
        ],
    )
    def test_append_batch_save_names(
        self,
        sample_metadata,
        sample_target_data,
        sample_prediction_data,
        tmp_path,
        save_names,
    ):
        n_samples = 2
        calendar = "julian"
        start_time = (2020, 1, 1, 0, 0, 0)
        initial_condition_times = get_initial_condition_times(
            start_time, calendar, n_samples
        )
        writer = DataWriterConfig(
            save_prediction_files=True,
            save_monthly_files=True,
            names=save_names,
        ).build_paired(
            experiment_dir=str(tmp_path),
            initial_condition_times=initial_condition_times,
            n_timesteps=4,  # unused
            timestep=TIMESTEP,
            variable_metadata=sample_metadata,
            coords={"lat": np.arange(4), "lon": np.arange(5)},
            dataset_metadata=DatasetMetadata(),
        )
        start_time = (2020, 1, 1, 0, 0, 0)
        end_time = (2020, 1, 1, 12, 0, 0)
        batch_time = self.get_batch_time(
            start_time=start_time,
            end_time=end_time,
            freq="6h",
            n_initial_conditions=n_samples,
        )
        writer.append_batch(
            batch=get_paired_data(
                prediction=sample_prediction_data,
                reference=sample_target_data,
                time=batch_time,
            ),
        )
        writer.finalize()
        dataset = Dataset(tmp_path / "autoregressive_predictions.nc", "r")
        expected_variables = (
            set(save_names).intersection(sample_prediction_data)
            if save_names is not None
            else set(sample_prediction_data.keys())
        )
        assert set(dataset.variables.keys()) == expected_variables.union(
            {"init_time", "time", "lat", "lon", "valid_time"}
        )
        expected_prediction_variables = set(sample_prediction_data.keys())
        if save_names is not None:
            expected_prediction_variables = expected_prediction_variables.intersection(
                save_names
            )
        dataset = Dataset(tmp_path / "monthly_mean_predictions.nc", "r")
        expected_variables = (
            set(save_names)
            if save_names is not None
            else set(sample_target_data.keys())
        )
        assert set(dataset.variables.keys()) == expected_prediction_variables.union(
            {
                "init_time",
                "time",
                "valid_time",
                "counts",
                "lat",
                "lon",
            }
        )

    @pytest.mark.parametrize(
        "sample_target_data, sample_prediction_data",
        [pytest.param((2, 3, 4, 5), (2, 3, 4, 5), id="LatLon")],
        indirect=True,
    )
    def test_append_batch_data_time_mismatch(
        self, sample_metadata, sample_target_data, sample_prediction_data, tmp_path
    ):
        n_samples = 2
        calendar = "julian"
        start_time = (2020, 1, 1, 0, 0, 0)
        initial_condition_times = get_initial_condition_times(
            start_time, calendar, n_samples
        )
        writer = DataWriterConfig(
            save_prediction_files=True,
            save_monthly_files=True,
            names=None,
        ).build_paired(
            experiment_dir=str(tmp_path),
            initial_condition_times=initial_condition_times,
            n_timesteps=3,
            timestep=TIMESTEP,
            variable_metadata=sample_metadata,
            coords={"lat": np.arange(4), "lon": np.arange(5)},
            dataset_metadata=DatasetMetadata(),
        )
        end_time = (2020, 1, 1, 12, 0, 0)
        batch_time = self.get_batch_time(
            start_time=start_time,
            end_time=end_time,
            freq="6h",
            n_initial_conditions=n_samples + 1,
        )
        with pytest.raises(ValueError):
            writer.append_batch(
                batch=get_paired_data(
                    prediction=sample_prediction_data,
                    reference=sample_target_data,
                    time=batch_time,
                ),
            )

    def test_prediction_only_append_batch(self, sample_metadata, tmp_path, calendar):
        n_samples = 2
        start_time = (2020, 1, 1, 0, 0, 0)
        initial_condition_times = get_initial_condition_times(
            start_time, calendar, n_samples
        )
        n_timesteps = 8
        coarsen_factor = 2
        device = get_device()
        prediction_data = {
            "temp": torch.rand(
                (n_samples, n_timesteps // coarsen_factor, 4, 5), device=device
            ),
            "pressure": torch.rand(
                (n_samples, n_timesteps // coarsen_factor, 4, 5), device=device
            ),
        }
        reference_data = {
            "insolation": torch.rand(
                (n_samples, n_timesteps // coarsen_factor, 4, 5), device=device
            ),
        }

        region_config = FileWriterConfig(
            label="test_region",
            names=["pressure"],
            lat_extent=(1, 2),
            lon_extent=(1, 3),
            format=ZarrWriterConfig(),
        )

        writer = DataWriterConfig(
            save_prediction_files=True,
            save_monthly_files=True,
            names=None,
            time_coarsen=TimeCoarsenConfig(coarsen_factor),
            files=[region_config],
        ).build_paired(
            experiment_dir=str(tmp_path),
            initial_condition_times=initial_condition_times,
            n_timesteps=n_timesteps,
            variable_metadata=sample_metadata,
            coords={"lat": np.arange(4), "lon": np.arange(5)},
            timestep=TIMESTEP,
            dataset_metadata=DatasetMetadata(source={"inference_version": "1.0"}),
        )
        end_time = (2020, 1, 1, 18, 0, 0)
        batch_time = self.get_batch_time(
            start_time=start_time,
            end_time=end_time,
            freq="6h",
            n_initial_conditions=n_samples,
            calendar=calendar,
        )
        writer.append_batch(
            batch=get_paired_data(
                prediction=prediction_data,
                reference=reference_data,
                time=batch_time,
            ),
        )
        start_time_2 = (2020, 1, 2, 0, 0, 0)
        end_time_2 = (2020, 1, 2, 18, 0, 0)
        batch_time = self.get_batch_time(
            start_time=start_time_2,
            end_time=end_time_2,
            freq="6h",
            n_initial_conditions=n_samples,
            calendar=calendar,
        )
        writer.append_batch(
            batch=get_paired_data(
                prediction=prediction_data,
                reference=reference_data,
                time=batch_time,
            ),
        )
        writer.finalize()

        with xr.open_dataset(
            tmp_path / "autoregressive_predictions.nc",
            decode_timedelta=False,
        ) as ds:
            assert "temp" in ds
            expected_shape = (n_samples, n_timesteps // coarsen_factor, 4, 5)
            assert ds.temp.shape == expected_shape
            assert ds.valid_time.shape == expected_shape[:2]
            assert set(ds.data_vars) == {"temp", "pressure"}
            assert ds.attrs["title"] == "ACE autoregressive predictions data file"
            assert ds.attrs["source.inference_version"] == "1.0"

        with xr.open_dataset(
            tmp_path / "autoregressive_target.nc",
            decode_timedelta=False,
        ) as ds:
            assert set(ds.data_vars) == {"insolation"}

        with xr.open_dataset(
            tmp_path / "monthly_mean_predictions.nc", decode_timedelta=False
        ) as ds:
            assert ds.counts.sum() == n_samples * n_timesteps
            assert np.sum(np.isnan(ds["temp"])) == 0
            assert np.sum(np.isnan(ds["pressure"])) == 0
            assert np.all(ds.init_time.dt.year.values > 0)
            assert np.all(ds.init_time.dt.year.values >= 0)
            assert np.all(ds.valid_time.dt.month.values >= 0)
            assert set(ds.data_vars) == {"temp", "pressure"}
            assert set(ds.coords) == {
                "init_time",
                "valid_time",
                "counts",
                "lat",
                "lon",
                "time",
            }
            assert ds.attrs["title"] == "ACE monthly mean predictions data file"
            assert ds.attrs["source.inference_version"] == "1.0"

        with xr.open_dataset(
            tmp_path / "test_region_predictions.zarr", decode_timedelta=False
        ) as ds:
            assert "pressure" in ds
            assert "temp" not in ds
            assert ds.pressure.shape == (n_samples, n_timesteps, 2, 3)
            assert ds.pressure.dims == ("sample", "time", "lat", "lon")
            for key in ["init_time", "valid_time"]:
                assert key in ds.coords and key not in ds.data_vars
            assert ds.pressure.encoding["shards"][1] == batch_time.shape[1]
            assert ds.pressure.encoding["chunks"] == (1, 1, 2, 3)
            assert ds.attrs["title"] == "ACE test region predictions data"
            assert ds.attrs["source.inference_version"] == "1.0"

    def test_append_batch_separate_ics(
        self,
        sample_metadata,
        tmp_path,
    ):
        n_samples = 2
        calendar = "julian"
        start_time = (2020, 1, 1, 0, 0, 0)
        initial_condition_times = get_initial_condition_times(
            start_time, calendar, n_samples, separation_timedelta=TIMESTEP
        )
        n_timesteps = 8
        coarsen_factor = 2
        n_lat, n_lon = 4, 5

        device = get_device()
        prediction_data = {
            "temp": torch.rand(
                (n_samples, n_timesteps // coarsen_factor, n_lat, n_lon), device=device
            ),
            "pressure": torch.rand(
                (n_samples, n_timesteps // coarsen_factor, n_lat, n_lon), device=device
            ),
        }
        reference_data = {
            "insolation": torch.rand(
                (n_samples, n_timesteps // coarsen_factor, n_lat, n_lon), device=device
            ),
        }

        region_config = FileWriterConfig(
            label="test_region",
            names=["pressure", "temp"],
            separate_ensemble_members=True,
            format=ZarrWriterConfig(),
        )
        writer = DataWriterConfig(
            save_prediction_files=False,
            save_monthly_files=False,
            names=None,
            time_coarsen=None,
            files=[region_config],
        ).build_paired(
            experiment_dir=str(tmp_path),
            initial_condition_times=initial_condition_times,
            n_timesteps=n_timesteps,
            variable_metadata=sample_metadata,
            coords={"lat": np.arange(n_lat), "lon": np.arange(n_lon)},
            timestep=TIMESTEP,
            dataset_metadata=DatasetMetadata(source={"inference_version": "1.0"}),
        )
        end_time = (2020, 1, 1, 18, 0, 0)
        batch_time = self.get_batch_time(
            start_time=start_time,
            end_time=end_time,
            freq="6h",
            n_initial_conditions=n_samples,
            calendar=calendar,
            ic_timedelta=datetime.timedelta(hours=6),
        )
        writer.append_batch(
            batch=get_paired_data(
                prediction=prediction_data, reference=reference_data, time=batch_time
            ),
        )
        start_time_2 = (2020, 1, 2, 0, 0, 0)
        end_time_2 = (2020, 1, 2, 18, 0, 0)
        batch_time = self.get_batch_time(
            start_time=start_time_2,
            end_time=end_time_2,
            freq="6h",
            n_initial_conditions=n_samples,
            calendar=calendar,
            ic_timedelta=datetime.timedelta(hours=6),
        )
        writer.append_batch(
            batch=get_paired_data(
                prediction=prediction_data,
                reference=reference_data,
                time=batch_time,
            ),
        )
        writer.finalize()

        for i in range(n_samples):
            expected_time = (
                np.array(
                    [
                        cftime.DatetimeJulian(2020, 1, 1, 0, 0, 0) + i * TIMESTEP
                        for i in range(n_timesteps)
                    ],
                )
                + datetime.timedelta(hours=6) * i
            )
            with xr.open_dataset(
                tmp_path / f"test_region_predictions_ic000{i}.zarr"
            ) as ds:
                assert "pressure" in ds
                assert "temp" in ds
                assert ds.pressure.shape == (n_timesteps, n_lat, n_lon)
                np.testing.assert_equal(ds.time.values, expected_time)


@pytest.mark.filterwarnings("ignore:.*enabled in DataWriterConfig:FutureWarning")
def test_default_netcdf_writers_record_data_writer_io(tmp_path):
    """The default config writes netCDF only, so its storage calls must be timed
    for the data_writer breakdown to account for them."""
    n_initial_conditions, n_times = 2, 3
    shape = (n_initial_conditions, n_times, 4, 5)
    initial_condition_times = get_initial_condition_times(
        (2020, 1, 1, 0, 0, 0), "julian", n_initial_conditions
    )
    batch_time = xr.DataArray(
        np.array(
            [[cftime.DatetimeJulian(2020, 1, 1) + i * TIMESTEP for i in range(n_times)]]
            * n_initial_conditions
        ),
        dims=["sample", "time"],
    )
    writer = DataWriterConfig().build_paired(
        experiment_dir=str(tmp_path),
        initial_condition_times=initial_condition_times,
        n_timesteps=n_times,
        timestep=TIMESTEP,
        variable_metadata={},
        coords={"lat": np.arange(4), "lon": np.arange(5)},
        dataset_metadata=DatasetMetadata.from_env(),
    )
    data = {"var": torch.rand(shape, device=get_device())}
    with GlobalTimer():
        timer = GlobalTimer.get_instance()
        writer.append_batch(get_paired_data(data, data, batch_time))
        writer.finalize()
        durations = timer.get_durations()
    assert durations["data_writer_io"] > 0.0


def test_data_writer_validate_filenames_duplicate():
    config1 = FileWriterConfig(
        label="region1",
        names=["var1"],
    )
    config2 = FileWriterConfig(
        label="region1",  # duplicate label
        names=["var2"],
    )
    with pytest.raises(ValueError):
        DataWriterConfig(
            files=[config1, config2],
        )


@pytest.mark.parametrize(
    "kwargs, expected_flags",
    [
        pytest.param({}, ["save_prediction_files", "save_monthly_files"], id="default"),
        pytest.param(
            {"save_monthly_files": False}, ["save_prediction_files"], id="prediction"
        ),
        pytest.param(
            {"save_prediction_files": False}, ["save_monthly_files"], id="monthly"
        ),
    ],
)
def test_legacy_file_flags_warn_when_enabled(kwargs, expected_flags):
    with pytest.warns(FutureWarning, match="deprecated") as record:
        DataWriterConfig(**kwargs)
    message = str(record[0].message)
    for flag in ["save_prediction_files", "save_monthly_files"]:
        assert (flag in message) == (flag in expected_flags)
    assert "files:" in message


@pytest.mark.parametrize(
    "files", [None, [FileWriterConfig(label="region")]], ids=["no_files", "files"]
)
def test_legacy_file_flags_disabled_do_not_warn(files):
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        DataWriterConfig(
            save_prediction_files=False, save_monthly_files=False, files=files
        )


def _legacy_files_snippet(message: str) -> dict:
    snippet = message.split(":\n\n", 1)[1].split("\nEach entry", 1)[0]
    return yaml.safe_load(snippet)


def _write_two_batches(config: DataWriterConfig, path: str):
    n_samples, n_times_per_batch, n_lat, n_lon = 2, 4, 4, 5
    writer = config.build_paired(
        experiment_dir=path,
        initial_condition_times=get_initial_condition_times(
            (2020, 1, 1, 0, 0, 0), "julian", n_samples
        ),
        n_timesteps=2 * n_times_per_batch,
        timestep=TIMESTEP,
        variable_metadata={},
        coords={"lat": np.arange(n_lat), "lon": np.arange(n_lon)},
        dataset_metadata=DatasetMetadata(source={"inference_version": "1.0"}),
    )
    generator = torch.Generator().manual_seed(0)
    shape = (n_samples, n_times_per_batch, n_lat, n_lon)
    for i_batch in range(2):
        start = cftime.DatetimeJulian(2020, 1, 1) + i_batch * n_times_per_batch * (
            TIMESTEP
        )
        batch_time = xr.DataArray(
            np.array(
                [[start + i * TIMESTEP for i in range(n_times_per_batch)]] * n_samples
            ),
            dims=["sample", "time"],
        )
        prediction = {
            name: torch.rand(shape, generator=generator)
            for name in ["temp", "pressure", "precipitation"]
        }
        reference = {
            name: torch.rand(shape, generator=generator)
            for name in ["temp", "pressure", "humidity"]
        }
        writer.append_batch(get_paired_data(prediction, reference, batch_time))
    writer.finalize()


def test_legacy_file_flags_migration_advice_writes_identical_files(tmp_path):
    with pytest.warns(FutureWarning) as record:
        legacy_config = DataWriterConfig(
            names=["temp", "pressure"], time_coarsen=TimeCoarsenConfig(2)
        )
    migrated_config = dacite.from_dict(
        DataWriterConfig,
        {
            **_legacy_files_snippet(str(record[0].message)),
            "save_prediction_files": False,
            "save_monthly_files": False,
        },
        config=dacite.Config(strict=True),
    )
    legacy_dir, migrated_dir = tmp_path / "legacy", tmp_path / "migrated"
    legacy_dir.mkdir()
    migrated_dir.mkdir()
    _write_two_batches(legacy_config, str(legacy_dir))
    _write_two_batches(migrated_config, str(migrated_dir))

    filenames = sorted(p.name for p in legacy_dir.iterdir())
    assert filenames == [
        "autoregressive_predictions.nc",
        "autoregressive_target.nc",
        "monthly_mean_predictions.nc",
        "monthly_mean_target.nc",
    ]
    assert sorted(p.name for p in migrated_dir.iterdir()) == filenames
    for filename in filenames:
        with (
            xr.open_dataset(legacy_dir / filename, decode_timedelta=False) as legacy,
            xr.open_dataset(
                migrated_dir / filename, decode_timedelta=False
            ) as migrated,
        ):
            xr.testing.assert_identical(legacy, migrated)


@pytest.mark.parametrize(
    ["init_times", "batch_time", "expected"],
    [
        pytest.param(
            np.array([cftime.DatetimeJulian(2020, 1, 1, 0, 0, 0) for _ in range(3)]),
            np.array(
                [
                    xr.date_range(
                        cftime.DatetimeJulian(2020, 1, 1, 0, 0, 0),
                        freq="6h",
                        periods=3,
                        use_cftime=True,
                    ).values
                    for _ in range(3)
                ]
            ),
            np.array(
                [
                    MICROSECONDS_PER_SECOND * SECONDS_PER_HOUR * i
                    for i in range(0, 18, 6)
                ]
            ),
            id="init_same",
        ),
        pytest.param(
            np.array(
                [cftime.DatetimeJulian(2020, 1, 1, 6 * i, 0, 0) for i in range(3)]
            ),
            np.array(
                [
                    xr.date_range(
                        cftime.DatetimeJulian(2020, 1, 1, 6 * i, 0, 0),
                        freq="6h",
                        periods=3,
                        use_cftime=True,
                    )
                    for i in range(3)
                ]
            ),
            np.array(
                [
                    MICROSECONDS_PER_SECOND * SECONDS_PER_HOUR * i
                    for i in range(0, 18, 6)
                ]
            ),
            id="init_different",
        ),
        pytest.param(
            np.array(
                [cftime.DatetimeJulian(2020, 1, 1, 6 * i, 0, 0) for i in range(3)]
            ),
            np.array(
                [
                    xr.date_range(
                        cftime.DatetimeJulian(2020, 1, 2, 6 * i, 0, 0),
                        freq="6h",
                        periods=3,
                        use_cftime=True,
                    )
                    for i in range(3)
                ]
            ),
            np.array(
                [
                    MICROSECONDS_PER_SECOND * SECONDS_PER_HOUR * i
                    for i in range(24, 42, 6)
                ]
            ),
            id="not_initial_time_window",
        ),
    ],
)
def test_get_batch_lead_times_microseconds(init_times, batch_time, expected):
    lead_time_seconds = get_batch_lead_time_microseconds(init_times, batch_time)
    assert lead_time_seconds.shape == expected.shape
    np.testing.assert_equal(lead_time_seconds, expected)


def test_get_batch_lead_time_microseconds_length_mismatch():
    init_times = np.array(
        [cftime.DatetimeJulian(2020, 1, 1, 6 * i, 0, 0) for i in range(3)]
    )
    batch_time = np.array(
        [
            xr.date_range(
                cftime.DatetimeJulian(2020, 1, 2, 6 * i, 0, 0),
                freq="6h",
                periods=3,
                use_cftime=True,
            ).values
            for i in range(2)
        ],
    )
    with pytest.raises(ValueError):
        get_batch_lead_time_microseconds(init_times, batch_time)


def test_get_batch_lead_time_microseconds_inconsistent_samples():
    init_times = np.array(
        [cftime.DatetimeJulian(2020, 1, 1, 6, 0, 0) for _ in range(2)]
    )
    batch_time = np.array(
        [
            xr.date_range(
                cftime.DatetimeJulian(2020, 1, 1, 6, 0, 0),
                freq="6h",
                periods=3,
                use_cftime=True,
            ),
            xr.date_range(
                cftime.DatetimeJulian(2020, 1, 1, 12, 0, 0),
                freq="6h",
                periods=3,
                use_cftime=True,
            ),
        ]
    )
    with pytest.raises(ValueError):
        get_batch_lead_time_microseconds(init_times, batch_time)


@pytest.mark.parametrize(
    ["years_ahead", "overflow"],
    [
        pytest.param(1e2, False, id="100_years_OK"),
        pytest.param(1e4, False, id="10_000_years_OK"),
        pytest.param(1e6, True, id="1_000_000_years_fails"),
    ],
)
def test_get_batch_lead_time_microseconds_overflow(years_ahead, overflow):
    init_times = np.array([cftime.DatetimeNoLeap(2020, 1, 1)])
    batch_time = np.array([cftime.DatetimeNoLeap(2020 + years_ahead, 1, 1)])[:, None]
    days_per_year_noleap = 365
    seconds_per_day = 86400
    expected_lead_time_microseconds = (
        MICROSECONDS_PER_SECOND * seconds_per_day * days_per_year_noleap * years_ahead
    )
    if not overflow:
        lead_time = get_batch_lead_time_microseconds(init_times, batch_time)
        assert lead_time.item() == expected_lead_time_microseconds
    else:
        with pytest.raises(OverflowError):
            get_batch_lead_time_microseconds(init_times, batch_time)
