import dataclasses
from collections.abc import Sequence

import torch
import xarray as xr

from fme.core.histogram import ComparedDynamicHistograms

from .build_context import MetricBuildContext, maybe_filter
from .data import InferenceBatchData, MetricBuildResult, SubAggregator


@dataclasses.dataclass
class HistogramMetricConfig:
    """
    Parameters:
        variables: when set, filter the aggregator to these variables only —
            no histogram (plot or percentile) is emitted for variables not
            in this list.
        name: log prefix and wandb key prefix. The earth mover's distance
            metric ``emd_norm`` is logged under this prefix for every
            variable that passed ``variables``, along with its
            ``channel_mean``.
        enabled: master toggle for the metric.
        strict: raise if the metric can't be built.
        percentile_variables: when set, only these variables get the
            99.9999th-percentile (and any other configured percentile)
            scalar metrics emitted. The histogram plot is still emitted
            for every variable that passed ``variables``. Defaults to
            None (emit percentile keys for every variable that passed
            ``variables`` — current behaviour). Use to restrict the noisy
            tail-percentile keys to a small list (e.g. precipitation
            only) while keeping the histogram plot cohort-wide.
    """

    variables: list[str] | None = None
    name: str = "histogram"
    enabled: bool = False
    strict: bool = True
    percentile_variables: list[str] | None = None

    def __post_init__(self):
        if self.variables is not None and self.percentile_variables is not None:
            extra = set(self.percentile_variables) - set(self.variables)
            if extra:
                raise ValueError(
                    f"percentile_variables contains names not in variables: "
                    f"{sorted(extra)}"
                )

    def get_name(self) -> str:
        return self.name

    def build(self, ctx: MetricBuildContext) -> MetricBuildResult:
        agg: SubAggregator = HistogramAggregator(
            percentile_variables=self.percentile_variables,
            channel_mean_names=ctx.channel_mean_names,
        )
        return MetricBuildResult(aggregator=maybe_filter(agg, self.variables))


class HistogramAggregator:
    """
    Histograms of the target and prediction of each variable.

    As well as the histogram plots and percentiles, logs ``emd_norm``, the
    earth mover's distance between the prediction and target histograms
    divided by the mean absolute deviation of the target from its median,
    for each variable and as a ``channel_mean`` over variables. The
    ``channel_mean`` is NaN if ``emd_norm`` is NaN for any of its variables,
    which is the case when a variable has no finite prediction values or its
    histogram bins are too wide to resolve its target values.
    """

    def __init__(
        self,
        percentile_variables: list[str] | None = None,
        channel_mean_names: Sequence[str] | None = None,
    ):
        """
        Args:
            percentile_variables: Names of variables to log percentiles for.
                If None, percentiles are logged for all variables.
            channel_mean_names: Names of variables whose emd_norm will be
                averaged. Names which are not recorded, such as ones removed
                by a variable filter, or which have no target values are
                ignored, and channel_mean is not logged if none remain. If
                None, all variables are averaged.
        """
        self._histograms = ComparedDynamicHistograms(n_bins=200, percentiles=[99.9999])
        self._percentile_variables: set[str] | None = (
            None if percentile_variables is None else set(percentile_variables)
        )
        self._channel_mean_names = channel_mean_names

    @torch.no_grad()
    def record_batch(
        self,
        data: InferenceBatchData,
    ):
        self._histograms.record_batch(data.target, data.prediction)

    def _get_emd_norm_logs(self) -> dict[str, float]:
        emd_norm = self._histograms.get_emd_norm()
        if self._channel_mean_names is None:
            channel_mean_names = list(emd_norm)
        else:
            channel_mean_names = [
                name for name in self._channel_mean_names if name in emd_norm
            ]
        logs = {f"emd_norm/{name}": value for name, value in emd_norm.items()}
        if channel_mean_names:
            logs["emd_norm/channel_mean"] = sum(
                emd_norm[name] for name in channel_mean_names
            ) / len(channel_mean_names)
        return logs

    @torch.no_grad()
    def get_logs(self, label: str):
        logs = self._histograms.get_wandb(
            percentile_variables=self._percentile_variables
        )
        logs.update(self._get_emd_norm_logs())
        if label != "":
            logs = {f"{label}/{k}": v for k, v in logs.items()}
        return logs

    @torch.no_grad()
    def get_dataset(self) -> xr.Dataset:
        return self._histograms.get_dataset()
