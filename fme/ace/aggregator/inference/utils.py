import abc
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import ClassVar

import numpy as np
import torch
import xarray as xr

from fme.core.device import get_device

SAMPLE_DIM, TIME_DIM, LAT_DIM, LON_DIM = 0, 1, -2, -1


class Region(abc.ABC):
    @property
    @abc.abstractmethod
    def regional_weights(self) -> torch.Tensor: ...


@dataclass
class LatLonRegion(Region):
    lat: torch.Tensor
    lon: torch.Tensor
    lat_bounds: tuple[float, float]
    lon_bounds: tuple[float, float]
    horizontal_dims: ClassVar[tuple[int, int]] = (LAT_DIM, LON_DIM)

    def __post_init__(self):
        lat_mask = (
            (self.lat >= self.lat_bounds[0]) & (self.lat <= self.lat_bounds[1])
        ).unsqueeze(self.horizontal_dims[1])
        lon_mask = (
            (self.lon >= self.lon_bounds[0]) & (self.lon <= self.lon_bounds[1])
        ).unsqueeze(self.horizontal_dims[0])
        region_mask = torch.logical_and(lat_mask, lon_mask).float()
        cos_lat = torch.cos(torch.deg2rad(self.lat)).unsqueeze(self.horizontal_dims[1])
        self._regional_weights = region_mask * cos_lat

    @property
    def regional_weights(self) -> torch.Tensor:
        return self._regional_weights


@dataclass
class LatLonBoxConfig:
    """A named latitude-longitude box over which per-cell statistics are averaged.

    Parameters:
        name: Label used in logged metric keys.
        lat: Inclusive (south, north) latitude bounds in degrees.
        lon: Inclusive (west, east) longitude bounds in degrees, on the
            grid's own longitude convention (0-360 for ACE data).
    """

    name: str
    lat: Sequence[float]
    lon: Sequence[float]

    def __post_init__(self):
        if len(self.lat) != 2 or len(self.lon) != 2:
            raise ValueError(f"region {self.name}: lat and lon must each have 2 values")
        if self.lat[0] > self.lat[1]:
            raise ValueError(f"region {self.name}: lat bounds must be (south, north)")
        if self.lon[0] > self.lon[1]:
            raise ValueError(f"region {self.name}: lon bounds must be (west, east)")

    def build(self, lat: torch.Tensor, lon: torch.Tensor) -> LatLonRegion:
        return LatLonRegion(
            lat=lat,
            lon=lon,
            lat_bounds=(self.lat[0], self.lat[1]),
            lon_bounds=(self.lon[0], self.lon[1]),
        )


def compute_power_spectrum_by_sample(
    data: xr.DataArray,
    fs=1,
    time_dim: int = TIME_DIM,
    sample_dim: int = SAMPLE_DIM,
):
    """
    Compute the power spectral density of each sample of the input data.

    The returned density is one-sided and normalized so that its integral over
    frequency equals the mean square of the sample, i.e. it has units of the
    squared data units per cycle per year.

    Args:
        data: An array of shape (n_samples, n_time_steps) containing the data.
        fs: The sampling frequency, defaults to 1 sample per month.
        time_dim: Time dimension index
        sample_dim: Sample dimension index

    Returns:
        The frequencies in cycles per year, and the power spectral density with
        the same shape as the input data along the sample dimension.
    """
    if len(data.shape) != 2:
        raise ValueError(
            "Expected indicies to be of shape (sample, time) when calculating "
            f"power spectrum, got {data.shape}"
        )
    n_times = data.shape[time_dim]
    freqs = np.fft.rfftfreq(n_times, d=1 / fs)
    freqs_per_year = freqs / fs * 12.0
    samples_per_year = 12.0 * fs
    uhat = np.fft.rfft(data, axis=time_dim)
    power = np.abs(uhat) ** 2 / (n_times * samples_per_year)
    # the one-sided density must count the power of the negative frequencies,
    # which are not their own mirror image only at zero and Nyquist frequency
    doubled = np.ones(freqs.shape)
    doubled[1:] = 2.0
    if n_times % 2 == 0:
        doubled[-1] = 1.0
    power = power * np.expand_dims(doubled, axis=sample_dim)
    return freqs_per_year, power


def _compute_sample_mean_std(
    data: xr.DataArray,
    target_data: xr.DataArray | None = None,
    time_dim: int = TIME_DIM,
) -> float:
    """Compute the standard deviation of each sample in the data and return the
    average standard deviation across all samples.

    Args:
        data: The generated index data with sample and a time dims.
        target_data: (Optional) The target index data of the same shape. If
            provided, the generated standard deviations are normalized by the target
            standard deviation prior to computing the mean across samples.
        time_dim: Time dimension index
    """
    std_by_sample = np.nanstd(data, axis=time_dim)
    if target_data is not None:
        std_by_sample = std_by_sample / np.nanstd(target_data, axis=time_dim)
    return std_by_sample.mean().item()


def _calculate_power_spectrum_by_sample(
    timeseries: xr.DataArray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the power spectrum of each sample of a timeseries.

    Handles the case where samples have different lengths by truncating to
    the shortest length.
    """
    data_arrays = []
    data_lengths = []
    for sample in range(timeseries.sizes["sample"]):
        data_without_nan = timeseries.isel(sample=sample).dropna("time")
        data_arrays.append(data_without_nan)
        data_lengths.append(data_without_nan.sizes["time"])
    min_data_length = min(data_lengths)
    if max(data_lengths) != min_data_length:
        warnings.warn(
            "Samples have different lengths, truncating to shortest length "
            f"of {min_data_length} steps for power spectrum calculation. The maximum "
            f"input sample length is {max(data_lengths)} steps."
        )
    all_data = np.array(
        [
            data_array.isel(time=slice(0, min_data_length)).values
            for data_array in data_arrays
        ]
    )
    return compute_power_spectrum_by_sample(all_data)


def _calculate_sample_average_power_spectrum(
    timeseries: xr.DataArray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute power spectrum averaged across samples.

    See :func:`_calculate_power_spectrum_by_sample`.
    """
    freqs_per_year, power = _calculate_power_spectrum_by_sample(timeseries)
    return freqs_per_year, power.mean(axis=SAMPLE_DIM)


def anomalies_from_monthly_climo(
    data: torch.Tensor,
    time: xr.DataArray,
    time_dim: int = TIME_DIM,
) -> torch.Tensor:
    anomalies = torch.empty_like(data, device=data.device)
    for month in range(1, 13):
        month_mask = torch.tensor(
            time.dt.month.values == month, dtype=torch.bool, device=data.device
        )
        masked_data = data.where(
            month_mask, torch.tensor(float("nan"), device=data.device)
        )
        monthly_climo = (
            masked_data.nansum(dim=time_dim) / month_mask.sum(dim=time_dim)
        ).unsqueeze(dim=time_dim)
        anomalies = torch.where(month_mask, data - monthly_climo, anomalies)
    return anomalies


@dataclass
class UniqueMonths:
    years: torch.Tensor
    months: torch.Tensor

    @classmethod
    def from_arrays(cls, years: np.ndarray, months: np.ndarray) -> "UniqueMonths":
        if years.shape != months.shape:
            raise ValueError("Years and months arrays must have the same shape.")
        if years.ndim != 1:
            raise ValueError("Years and months arrays must be 1D.")
        unique_months_arr = np.unique(
            np.array(
                [(year, month) for year, month in zip(years, months)],
                dtype=("i,i"),
            ).astype("object")
        )
        return cls(
            years=torch.tensor(
                [unique_month[0] for unique_month in unique_months_arr],
                dtype=torch.int64,
                device=get_device(),
            ),
            months=torch.tensor(
                [unique_month[1] for unique_month in unique_months_arr],
                dtype=torch.int64,
                device=get_device(),
            ),
        )

    def __iter__(self):
        return zip(self.years, self.months)

    def __len__(self):
        return len(self.years)


def running_monthly_mean(
    data: torch.Tensor,
    time: xr.DataArray,
    n_months: int,
    time_dim: int = TIME_DIM,
    sample_dim: int = SAMPLE_DIM,
) -> tuple[torch.Tensor, UniqueMonths]:
    """Compute an n-month running mean of the input data.

    First compute the monthly mean of the data, then compute the running mean.
    """
    unique_months = UniqueMonths.from_arrays(
        time.dt.year.values.flatten(),
        time.dt.month.values.flatten(),
    )
    monthly_data = torch.full(
        (data.shape[sample_dim], len(unique_months)),
        fill_value=float("nan"),
        device=data.device,
    )
    running_monthly_data = torch.full_like(monthly_data, fill_value=float("nan"))
    for i_month, (year, month) in enumerate(unique_months):
        month_mask = torch.tensor(
            (time.dt.year.values == year.item())
            & (time.dt.month.values == month.item()),
            dtype=torch.bool,
            device=data.device,
        )
        masked_data = data.where(
            month_mask, torch.tensor(float("nan"), device=data.device)
        )
        monthly_data[:, i_month] = masked_data.nanmean(dim=TIME_DIM)
        if i_month >= n_months - 1:
            running_monthly_data[:, i_month] = monthly_data[
                :, i_month - n_months + 1 : i_month + 1
            ].nanmean(dim=time_dim)
    return running_monthly_data, unique_months


def convert_cftime_to_datetime_coord(time_coord: xr.DataArray) -> xr.DataArray:
    """Convert cftime array to datetime array that is approximately the same.
    We do this because it's necessary to plot data via plotly with datetime coordinates
    in order to get ticklabels that are intelligible, but we want to maintain a cftime
    coordinate for accuracy and saving raw data.
    """
    return xr.DataArray(
        data=[
            datetime(time.item().year, time.item().month, time.item().day)
            for time in time_coord
        ],
        dims=time_coord.dims,
    )


def compute_psd_band_power(
    freqs_per_year: np.ndarray,
    power: np.ndarray,
    period_bounds: tuple[float, float] = (2.0, 5.0),
) -> float:
    """Integrate the power spectrum over a frequency band defined by period bounds.

    Args:
        freqs_per_year: Frequency array in cycles per year.
        power: Power spectrum array (same length as freqs_per_year).
        period_bounds: (min_period, max_period) in years. Frequencies are
            selected as 1/max_period <= f <= 1/min_period.

    Returns:
        Trapezoidal-rule integral of power over the selected frequency band.
        Returns NaN if fewer than two frequency bins fall in the band.
    """
    min_period, max_period = period_bounds
    freq_lo = 1.0 / max_period
    freq_hi = 1.0 / min_period
    mask = (freqs_per_year >= freq_lo) & (freqs_per_year <= freq_hi)
    if mask.sum() < 2:
        return float("nan")
    return float(np.trapezoid(power[mask], freqs_per_year[mask]))
