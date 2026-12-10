import dataclasses
import datetime
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
import xarray as xr
from matplotlib.figure import Figure

from fme.core.device import get_device
from fme.core.distributed import Distributed
from fme.core.histogram import ComparedDynamicHistograms
from fme.core.typing_ import TensorMapping

from .annual import _get_min_samples
from .build_context import MetricBuildContext, MetricNotSupportedError, maybe_filter
from .data import InferenceBatchData, MetricBuildResult, SubAggregator


@dataclasses.dataclass
class AnnualEmdNormMetricConfig:
    """
    Earth mover's distance between the prediction and target histograms of
    each calendar year, normalized by the spread of that year's target.

    Parameters:
        variables: when set, filter the aggregator to these variables only.
        name: log prefix and wandb key prefix. A plot of the metric for each
            year is logged under ``series`` and its mean over years under
            ``mean``, for every variable that passed ``variables`` and for
            their ``channel_mean``.
        enabled: master toggle for the metric.
        strict: raise if the metric can't be built.
    """

    variables: list[str] | None = None
    name: str = "annual_emd_norm"
    enabled: bool = False
    strict: bool = True

    def get_name(self) -> str:
        return self.name

    def build(self, ctx: MetricBuildContext) -> MetricBuildResult:
        total_duration = ctx.n_timesteps * ctx.timestep
        if total_duration <= datetime.timedelta(days=730):
            raise MetricNotSupportedError(
                f"annual_emd_norm metric requires > ~2 years of data, "
                f"got {total_duration.days} days"
            )
        agg: SubAggregator = AnnualEmdNormAggregator(
            timestep=ctx.timestep,
            channel_mean_names=ctx.channel_mean_names,
        )
        return MetricBuildResult(aggregator=maybe_filter(agg, self.variables))


class AnnualEmdNormAggregator:
    """
    Earth mover's distance between the prediction and target histograms of
    each calendar year, divided by the mean absolute deviation of that year's
    target from its median.

    The values of all samples (ensemble members) are combined into the one
    prediction and one target histogram of each year. A year is reported only
    if every sample with data in that year has close to a full year of it.

    Logs a plot of the metric against year for each variable under ``series``
    and its mean over the reported years under ``mean``. The ``channel_mean``
    of a year is the mean of the metric over variables, and its entry under
    ``mean`` is the mean of this over years. A mean is NaN if any of the
    values averaged is NaN, which is the case for a variable in a year where
    it has no finite prediction values.
    """

    def __init__(
        self,
        timestep: datetime.timedelta,
        channel_mean_names: Sequence[str] | None = None,
        n_bins: int = 200,
    ):
        """
        Args:
            timestep: Time between successive steps of the data.
            channel_mean_names: Names of variables whose metric will be
                averaged. Names which are not recorded, such as ones removed
                by a variable filter, or which have no target values in a
                year are ignored, and channel_mean is not reported for a year
                if none remain. If None, all variables are averaged.
            n_bins: Number of bins of each histogram.
        """
        self._min_steps = _get_min_samples(timestep)
        self._channel_mean_names = channel_mean_names
        self._n_bins = n_bins
        self._histograms: dict[int, ComparedDynamicHistograms] = {}
        # number of steps recorded in each year for each sample of this process
        self._n_steps: dict[int, np.ndarray] = {}
        # target and prediction with no samples, for years without data
        self._empty_data: tuple[TensorMapping, TensorMapping] | None = None

    @torch.no_grad()
    def record_batch(self, data: InferenceBatchData):
        years = data.time.dt.year.values
        if self._empty_data is None:
            # new tensors, as views would keep the memory of the batch
            self._empty_data = (
                {k: v.new_empty((0, *v.shape[2:])) for k, v in data.target.items()},
                {k: v.new_empty((0, *v.shape[2:])) for k, v in data.prediction.items()},
            )
        for year in np.unique(years):
            in_year = years == year
            if int(year) not in self._n_steps:
                self._n_steps[int(year)] = np.zeros(years.shape[0], dtype=np.int64)
            self._n_steps[int(year)] += in_year.sum(axis=1)
            mask = torch.as_tensor(in_year)
            self._get_histograms(int(year)).record_batch(
                target={k: v[mask.to(v.device)] for k, v in data.target.items()},
                prediction={
                    k: v[mask.to(v.device)] for k, v in data.prediction.items()
                },
            )

    def _get_histograms(self, year: int) -> ComparedDynamicHistograms:
        if year not in self._histograms:
            self._histograms[year] = ComparedDynamicHistograms(
                n_bins=self._n_bins, percentiles=[]
            )
        return self._histograms[year]

    def _get_emd_norm(self) -> dict[int, dict[str, float]]:
        """
        The metric of each variable for each reported year.

        Must be called in every process when running distributed.
        """
        # every process must read the same histograms in the same order,
        # including those of years it has no data in
        years = _get_years_in_any_process(sorted(self._histograms))
        for year in years:
            if year not in self._histograms:
                if self._empty_data is None:
                    raise ValueError(
                        "No data has been recorded in this process, but data "
                        "has been recorded in another process"
                    )
                target, prediction = self._empty_data
                self._get_histograms(year).record_batch(target, prediction)
        min_steps = _reduce_min(
            [
                # the least steps of any sample which has data in the year
                min(
                    (n for n in self._n_steps.get(year, []) if n > 0),
                    default=np.inf,
                )
                for year in years
            ]
        )
        return {
            year: self._histograms[year].get_emd_norm()
            for year, n_steps in zip(years, min_steps)
            if n_steps > self._min_steps
        }

    def _get_channel_mean(self, emd_norm: dict[str, float]) -> float | None:
        if self._channel_mean_names is None:
            names = list(emd_norm)
        else:
            names = [name for name in self._channel_mean_names if name in emd_norm]
        if not names:
            return None
        return sum(emd_norm[name] for name in names) / len(names)

    def _get_series(self) -> dict[str, dict[int, float]]:
        """
        The metric in each reported year, for each variable and for the
        channel mean.

        Must be called in every process when running distributed.
        """
        series: dict[str, dict[int, float]] = {}
        channel_mean: dict[int, float] = {}
        for year, emd_norm in self._get_emd_norm().items():
            for name, value in emd_norm.items():
                series.setdefault(name, {})[year] = value
            year_channel_mean = self._get_channel_mean(emd_norm)
            if year_channel_mean is not None:
                channel_mean[year] = year_channel_mean
        if channel_mean:
            series["channel_mean"] = channel_mean
        return series

    @torch.no_grad()
    def get_logs(self, label: str) -> dict[str, Any]:
        series = self._get_series()
        if not Distributed.get_instance().is_root():
            return {}
        logs: dict[str, Any] = {}
        for name, values in series.items():
            logs[f"series/{name}"] = _plot_series(name, values)
            logs[f"mean/{name}"] = float(np.mean(list(values.values())))
        if label != "":
            logs = {f"{label}/{k}": v for k, v in logs.items()}
        return logs

    @torch.no_grad()
    def get_dataset(self) -> xr.Dataset:
        series = self._get_series()
        if not Distributed.get_instance().is_root() or not series:
            return xr.Dataset()
        years = _fill_years(series)
        return xr.Dataset(
            {
                name: xr.DataArray(
                    [values.get(year, np.nan) for year in years], dims=("year",)
                )
                for name, values in series.items()
            },
            coords={"year": years},
        )


def _get_years_in_any_process(years: list[int]) -> list[int]:
    """
    The sorted years which are among the given years of any process.
    """
    dist = Distributed.get_instance()
    if not dist.is_distributed():
        return sorted(years)
    bounds = torch.tensor(
        [-min(years, default=np.inf), max(years, default=-np.inf)],
        dtype=torch.float64,
        device=get_device(),
    )
    bounds = dist.reduce_max(bounds)
    if not torch.all(torch.isfinite(bounds)):
        return []
    start, stop = -int(bounds[0]), int(bounds[1])
    present = torch.zeros(stop - start + 1, dtype=torch.float64, device=get_device())
    for year in years:
        present[year - start] = 1.0
    present = dist.reduce_max(present).cpu().numpy()
    return [start + int(i) for i in np.flatnonzero(present > 0)]


def _reduce_min(values: list[float]) -> list[float]:
    """
    The minimum of each value across processes.
    """
    dist = Distributed.get_instance()
    if not dist.is_distributed() or not values:
        return values
    negative = -torch.tensor(values, dtype=torch.float64, device=get_device())
    return (-dist.reduce_max(negative)).tolist()


def _fill_years(series: dict[str, dict[int, float]]) -> list[int]:
    """
    Every year from the first to the last reported for any name.
    """
    years = [year for values in series.values() for year in values]
    return list(range(min(years), max(years) + 1))


def _plot_series(name: str, values: dict[int, float]) -> Figure:
    fig = Figure()  # create directly for cleanup when it leaves scope
    ax = fig.add_subplot(1, 1, 1)
    # years which are not reported are plotted as gaps
    years = list(range(min(values), max(values) + 1))
    ax.plot(years, [values.get(year, np.nan) for year in years], marker="o")
    ax.set_title(name)
    ax.set_xlabel("year")
    ax.set_ylabel("emd_norm")
    fig.tight_layout()
    return fig
