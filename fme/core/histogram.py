import math
from collections import namedtuple
from collections.abc import Sequence
from typing import Literal, final

import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np
import torch
import xarray as xr

from fme.core.device import get_device
from fme.core.distributed import Distributed
from fme.core.metrics import quantile
from fme.core.typing_ import TensorMapping

EPSILON = 1.0e-6

_Histogram = namedtuple("_Histogram", ["counts", "bin_edges"])

_SOURCES: tuple[Literal["target", "prediction"], ...] = ("target", "prediction")


def _add_trailing_slash(s):
    if len(s) == 0 or s.endswith("/"):
        return s
    else:
        return s + "/"


def _format_percentile_for_metric_key(p: float, reference_percentile: float) -> str:
    r"""
    Format *p* (the percentile passed to tail routines) for wandb keys.

    When *p* matches the configured reference (upper tail), use ``str(reference)``
    so keys match e.g. ``99.9th-percentile``. For complementary tails
    (``p = 100 - reference``), round using the reference's fractional width
    (e.g. ref ``99.9999`` -> ``0.0001``).
    """
    if p == reference_percentile:
        return str(reference_percentile)

    # decimal places in the reference percentile
    s = repr(reference_percentile)
    if "." not in s:
        return str(int(s))
    decimal_places = len(s.split(".")[1])

    rounded = round(p, decimal_places)
    if decimal_places == 0:
        return str(int(rounded))
    return f"{rounded:.{decimal_places}f}"


def trim_zero_bins(
    counts: np.ndarray, bin_edges: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Trim bins with zero counts from the edges of the histogram.

    Args:
        counts: array of counts for each bin, with bins as the last dimension.
            When there are leading dimensions, only bins which have zero counts
            across all of them are trimmed, so that the trimmed histograms
            continue to share their bins.
        bin_edges: 1D array of bin edges

    Returns:
        counts, bin_edges: trimmed arrays
    """
    mask = np.any(counts.reshape(-1, counts.shape[-1]) > 0, axis=0)
    first_nonzero = np.argmax(mask)
    last_nonzero = len(mask) - np.argmax(mask[::-1])
    return (
        counts[..., first_nonzero:last_nonzero],
        bin_edges[first_nonzero : last_nonzero + 1],
    )


def _finite_values(value: torch.Tensor) -> tuple[torch.Tensor, float, float] | None:
    """
    Get the finite values of a tensor and their range.

    Args:
        value: 1D tensor of values

    Returns:
        The finite values with their minimum and maximum, or None if there
        are no finite values.
    """
    if value.numel() == 0:
        return None
    vmin, vmax = _min_max(value)
    if not (math.isfinite(vmin) and math.isfinite(vmax)):
        value = value[torch.isfinite(value)]
        if value.numel() == 0:
            return None
        vmin, vmax = _min_max(value)
    return value, vmin, vmax


def _reduce_range(vmin: float, vmax: float) -> tuple[float, float]:
    """
    Get the range which contains the given range in every process.

    Args:
        vmin: Minimum value in this process, or inf if it has no values.
        vmax: Maximum value in this process, or -inf if it has no values.

    Returns:
        The minimum and maximum across all processes.
    """
    dist = Distributed.get_instance()
    if not dist.is_distributed():
        return vmin, vmax
    # reduce both bounds in one communication, as the maximum of (-vmin, vmax)
    bounds = torch.tensor([-vmin, vmax], dtype=torch.float64, device=get_device())
    bounds = dist.reduce_max(bounds)
    return -float(bounds[0]), float(bounds[1])


def _min_max(value: torch.Tensor) -> tuple[float, float]:
    # the result is non-finite if any value is non-finite
    vmin, vmax = torch.aminmax(value)
    return float(vmin), float(vmax)


def _get_bins(vmin: float, vmax: float, n_bins: int) -> tuple[int, int]:
    """
    Get the bins which contain a range of values.

    Bins have a width of a power of two and edges at multiples of that width,
    so that bins found for one range of values can always be combined into
    the bins found for a range which contains it.

    Args:
        vmin: Minimum value to be contained.
        vmax: Maximum value to be contained, which must be greater than vmin.
        n_bins: Number of bins.

    Returns:
        level: The bins have a width of two to the power of this level,
            which is the smallest for which the bins contain the range.
        start: The left edge of the first bin, in units of the bin width.
    """
    # the bins cannot contain the range at any level smaller than this
    level = math.frexp((vmax - vmin) / n_bins)[1] - 1
    while True:
        width = math.ldexp(1.0, level)
        first, last = math.floor(vmin / width), math.floor(vmax / width)
        n_empty = n_bins - (last - first + 1)
        if n_empty >= 0:
            # center the range within the bins
            return level, first - n_empty // 2
        level += 1


def _bin_counts(arr: torch.Tensor, level: int, start: int, n_bins: int) -> torch.Tensor:
    """
    Count the values of a tensor in each of the bins described by _get_bins.
    Values outside of the range of the bins are counted in the first or last
    bin.

    Args:
        arr: 1D tensor of finite values.
        level: The bins have a width of two to the power of this level.
        start: The left edge of the first bin, in units of the bin width.
        n_bins: Number of bins.

    Returns:
        Tensor of counts for each bin.
    """
    if arr.dtype != torch.float64:
        # float64 is not available on all devices
        arr = arr.to(torch.float32)
    # multiplying by a power of two is exact, so a value is always put in
    # the same bin as it would be if counted at a lower level and combined
    i_bin = (arr * math.ldexp(1.0, -level)).floor_().long()
    # unless a negative value underflows to zero, which is in the next bin
    i_bin -= ((i_bin == 0) & (arr < 0)).long()
    i_bin -= start
    i_bin.clamp_(0, n_bins - 1)
    # use bincount for speed
    return torch.bincount(i_bin, minlength=n_bins)


class DynamicHistogram:
    """
    Histograms of one or more series of values, which dynamically bin values
    into a fixed number of bins of constant width. A separate histogram is
    kept for each series, and the same bins are used for all series, so
    that the histograms can be compared bin by bin.

    The bins have a width of a power of two and edges at multiples of that
    width, with the smallest width for which the bins contain the range of
    all values added. When a new value is added to any series that goes out
    of range of the current bins, the bins are combined into wider ones
    which contain it. The bins and counts therefore do not depend on the
    order in which values are added.

    When running distributed, ``add`` does not communicate with other
    processes, and may be called a different number of times in each.
    ``get_counts`` and ``get_bin_edges`` combine the histograms of the
    data-parallel processes, giving the histogram of the values added in all
    of them, and must be called in the same order in every process. The
    ``counts`` attribute has the counts of this process only, in the bins
    of ``bin_edges``, which contain the values of other processes once
    either of those methods has been called.
    """

    def __init__(self, n_series: int = 1, n_bins: int = 300):
        """
        Args:
            n_series: Number of series of values to keep histograms of.
            n_bins: Number of bins to use for the histogram. The "effective"
                number of bins may be as small as half this number of bins,
                as there may be bins greater than the max or less than the
                min value with no samples in them. For any one series it may
                be smaller still, as the bins span the range of the values of
                all series.
        """
        self._n_series = n_series
        self._n_bins = n_bins
        self.counts = np.zeros((n_series, n_bins), dtype=np.int64)
        # the range of the finite values which have been added
        self._vmin, self._vmax = math.inf, -math.inf
        # the level and start of the bins, as described by _get_bins
        self._bins: tuple[int, int] | None = None
        self._epsilon: float = EPSILON

    @property
    def bin_edges(self) -> np.ndarray | None:
        """
        The bin edges in this process, or None if it has no finite values
        and has not been given the range of the values of other processes.
        """
        if self._bins is None:
            return None
        level, start = self._bins
        return np.asarray(
            [math.ldexp(float(start + i), level) for i in range(self._n_bins + 1)]
        )

    def add(self, values: Sequence[torch.Tensor]):
        """
        Add new values to the histograms. Non-finite values are ignored.

        Args:
            values: 1D tensor of values to add for each series, which may
                differ in length between series.
        """
        if len(values) != self._n_series:
            raise ValueError(
                f"expected values for {self._n_series} series, got {len(values)}"
            )
        finite_values = [_finite_values(value) for value in values]
        ranges = [(vmin, vmax) for _, vmin, vmax in filter(None, finite_values)]
        if not ranges:
            return
        # the bins must contain the values of all series
        level, start = self._extend_range(
            min(vmin for vmin, _ in ranges), max(vmax for _, vmax in ranges)
        )
        for i_series, finite in enumerate(finite_values):
            if finite is not None:
                self.counts[i_series] += (
                    _bin_counts(finite[0], level, start, self._n_bins).cpu().numpy()
                )

    def _extend_range(self, vmin: float, vmax: float) -> tuple[int, int]:
        """
        Make the bins contain the given range of values as well as the range
        of the values already added, and return their level and start.
        """
        self._vmin, self._vmax = min(self._vmin, vmin), max(self._vmax, vmax)
        # pad the range to avoid the case where vmin == vmax
        pad = self._epsilon * max(1.0, abs(self._vmin), abs(self._vmax))
        level, start = _get_bins(self._vmin - pad, self._vmax + pad, self._n_bins)
        if self._bins is not None and self._bins != (level, start):
            old_level, old_start = self._bins
            new_counts = np.zeros_like(self.counts)
            for i_old in np.flatnonzero(np.any(self.counts > 0, axis=0)):
                # each old bin is within one new bin, as new bins are not
                # narrower and both have edges at multiples of their width
                i_new = ((old_start + int(i_old)) >> (level - old_level)) - start
                new_counts[:, i_new] += self.counts[:, i_old]
            self.counts = new_counts
        self._bins = (level, start)
        return level, start

    def _extend_range_to_all_processes(self):
        """
        Make the bins contain the values added in every process, so that
        every process has the same bins.
        """
        vmin, vmax = _reduce_range(self._vmin, self._vmax)
        if vmin <= vmax:
            self._extend_range(vmin, vmax)

    def get_counts(self) -> np.ndarray:
        """
        Get the counts of each series in each bin of ``get_bin_edges``,
        summed over all processes.

        Returns:
            Array of counts of shape (n_series, n_bins).
        """
        dist = Distributed.get_instance()
        if not dist.is_distributed():
            return self.counts
        self._extend_range_to_all_processes()
        # copy the counts, as the reduction modifies its input in-place
        counts = torch.tensor(self.counts, device=get_device())
        return dist.reduce_sum(counts).cpu().numpy()

    def get_bin_edges(self) -> np.ndarray:
        """
        Get the edges of bins which contain the values added in all
        processes, which are NaN if no finite values have been added.
        """
        if Distributed.get_instance().is_distributed():
            self._extend_range_to_all_processes()
        bin_edges = self.bin_edges
        if bin_edges is None:
            return np.full(self._n_bins + 1, np.nan)
        return bin_edges


def _get_nan_masks(data: TensorMapping) -> dict[str, torch.Tensor | None]:
    # assume the final two dimensions are the spatial dimensions and the
    # spatial pattern of NaNs is the same for all samples & time, but
    # can vary by variable
    ndim = next(iter(data.values())).ndim
    index = (slice(0, 1),) * (ndim - 2) + (slice(None), slice(None))
    return {
        k: v[index].isnan() if torch.any(v[index].isnan()) else None
        for k, v in data.items()
    }


def _select_unmasked(
    value: torch.Tensor, nan_mask: torch.Tensor | None
) -> torch.Tensor:
    """
    Flatten the values to one dimension, removing any which are masked.
    """
    if nan_mask is None:
        return value.flatten()
    mask = ~nan_mask.to(value.device).expand(*value.shape)
    return torch.masked_select(value, mask)


class DynamicHistogramAggregator:
    def __init__(
        self,
        n_bins: int,
        percentiles: list[float] | None = None,
    ) -> None:
        self.n_bins = n_bins
        self.percentiles = [99.9999] if percentiles is None else percentiles
        self._histograms: dict[str, DynamicHistogram] | None = None
        self._nan_masks: dict[str, torch.Tensor | None] | None = None

    @torch.no_grad()
    def record_batch(self, data: TensorMapping):
        if self._histograms is None or self._nan_masks is None:
            self._nan_masks = _get_nan_masks(data)
            self._histograms = {
                k: DynamicHistogram(n_series=1, n_bins=self.n_bins) for k in data
            }
        for k in data:
            # no matter what data shape is given, combine it all into one histogram
            self._histograms[k].add([_select_unmasked(data[k], self._nan_masks[k])])

    def get_histograms(self) -> dict[str, _Histogram]:
        if self._histograms is None:
            raise ValueError("No data has been added to the histogram")
        return_dict: dict[str, _Histogram] = {}
        for k, histogram in self._histograms.items():
            counts, bin_edges = trim_zero_bins(
                histogram.get_counts()[0, :], histogram.get_bin_edges()
            )
            return_dict[k] = _Histogram(counts, bin_edges)
        return return_dict

    def get_dataset(self) -> xr.Dataset:
        if self._histograms is None:
            raise ValueError("No data has been added to the histogram")
        data = {}
        for var_name, histogram in self._histograms.items():
            data[var_name] = xr.DataArray(
                histogram.get_counts()[0, :],
                dims=("bin",),
            )
            data[f"{var_name}_bin_edges"] = xr.DataArray(
                histogram.get_bin_edges(),
                dims=("bin_edges",),
            )
        return xr.Dataset(data)

    def _plot_histogram(self, histogram: _Histogram) -> matplotlib.figure.Figure:
        fig, ax = plt.subplots()
        normalized_counts = _normalize_histogram(histogram.counts, histogram.bin_edges)
        ax.step(
            histogram.bin_edges[:-1],
            normalized_counts,
            "-",
            where="post",
        )
        ax.set(yscale="log")
        plt.tight_layout()
        return fig

    def get_wandb(
        self, prefix: str = ""
    ) -> dict[str, float | matplotlib.figure.Figure]:
        return_dict = {}
        histograms = self.get_histograms()
        prefix = _add_trailing_slash(prefix)

        for field_name, histogram in histograms.items():
            fig = self._plot_histogram(histogram)
            return_dict[field_name] = fig
            plt.close(fig)
            for p in self.percentiles:
                return_dict[f"{prefix}{p}th-percentile/{field_name}"] = quantile(
                    histogram.bin_edges, histogram.counts, p / 100.0
                )
        return return_dict


class ComparedDynamicHistograms:
    """Histograms of target and prediction for multiple variables, plotted on
    the same axis for each variable. The target and prediction histograms of
    a variable use the same bins.
    """

    def __init__(
        self,
        n_bins: int,
        percentiles: list[float] | None = None,
        compute_percentile_frac: bool = False,
    ) -> None:
        self.n_bins = n_bins
        percentiles = [99.9999] if percentiles is None else percentiles
        self.percentiles = [p for p in percentiles]
        self._histograms: dict[str, DynamicHistogram] | None = None
        self._nan_masks: dict[str, torch.Tensor | None] | None = None
        self._variables: set[str] = set()
        self._compute_percentile_frac = compute_percentile_frac

    def _check_overlapping_keys(self, target: TensorMapping, prediction: TensorMapping):
        if not self._variables:
            self._variables = set(target.keys()).intersection(prediction.keys())
        if not self._variables:
            raise ValueError(
                "No overlapping keys between target and prediction variables. "
                f"target: {target.keys()}, prediction: {prediction.keys()}"
            )

        current_variables = set(target.keys()).intersection(prediction.keys())
        if current_variables != self._variables:
            raise ValueError(
                "Available comparison variables provided to record_batch differ "
                f"from initial call to record_batch.  initial: {self._variables}, "
                f"current: {current_variables}"
            )

    @torch.no_grad()
    def record_batch(self, target: TensorMapping, prediction: TensorMapping):
        self._check_overlapping_keys(target, prediction)
        target = {k: v for k, v in target.items() if k in self._variables}
        if self._histograms is None or self._nan_masks is None:
            # nan_masks are defined using the target data
            self._nan_masks = _get_nan_masks(target)
            self._histograms = {
                k: DynamicHistogram(n_series=len(_SOURCES), n_bins=self.n_bins)
                for k in target
            }
        for k in target:
            # no matter what data shape is given, combine it all into one
            # histogram for each of the target and prediction
            self._histograms[k].add(
                [
                    _select_unmasked(target[k], self._nan_masks[k]),
                    _select_unmasked(prediction[k], self._nan_masks[k]),
                ]
            )

    def _get_histograms(
        self,
    ) -> dict[str, dict[Literal["target", "prediction"], _Histogram]]:
        if self._histograms is None:
            raise ValueError("No data has been added to the histogram")
        return_dict: dict[str, dict[Literal["target", "prediction"], _Histogram]] = {}
        for k, histogram in self._histograms.items():
            # trimmed together, so target and prediction keep the same bins
            counts, bin_edges = trim_zero_bins(
                histogram.get_counts(), histogram.get_bin_edges()
            )
            return_dict[k] = {
                source: _Histogram(counts[i_source], bin_edges)
                for i_source, source in enumerate(_SOURCES)
            }
        return return_dict

    def _plot_histogram(
        self, target_histogram: _Histogram, prediction_histogram: _Histogram
    ) -> matplotlib.figure.Figure:
        fig, ax = plt.subplots()
        for histogram, label, line_style, color in zip(
            (target_histogram, prediction_histogram),
            ("target", "prediction"),
            ("-", "--"),
            ("C0", "C1"),
        ):
            normalized_counts = _normalize_histogram(
                histogram.counts, histogram.bin_edges
            )
            ax.step(
                histogram.bin_edges[:-1],
                normalized_counts,
                line_style,
                where="post",
                label=label,
                color=color,
            )
        ax.set(yscale="log")
        ax.legend()
        plt.tight_layout()
        return fig

    def get_wandb(
        self, percentile_variables: set[str] | None = None
    ) -> dict[str, float]:
        return_dict: dict[str, matplotlib.figure.Figure | float] = {}

        for field_name, histograms in self._get_histograms().items():
            target = histograms["target"]
            prediction = histograms["prediction"]
            fig = self._plot_histogram(target, prediction)
            return_dict[field_name] = fig
            plt.close(fig)
            emit_percentiles = (
                percentile_variables is None or field_name in percentile_variables
            )
            if emit_percentiles:
                for p in self.percentiles:
                    return_dict[f"target/{p}th-percentile/{field_name}"] = quantile(
                        target.bin_edges, target.counts, p / 100.0
                    )
                    return_dict[f"prediction/{p}th-percentile/{field_name}"] = quantile(
                        prediction.bin_edges, prediction.counts, p / 100.0
                    )
                    if self._compute_percentile_frac:
                        return_dict[
                            f"prediction_frac_of_target/{p}th-percentile/{field_name}"
                        ] = (
                            return_dict[f"prediction/{p}th-percentile/{field_name}"]
                            / return_dict[f"target/{p}th-percentile/{field_name}"]
                        )

        return return_dict

    @final
    def get_emd_norm(self) -> dict[str, float]:
        """
        Get the earth mover's distance between the prediction and target
        histograms of each variable, divided by the mean absolute deviation
        of the target from its median.

        The normalization is the earth mover's distance from the target of
        a prediction which is always the target's median, so a value of
        one is as far from the target as that constant prediction.

        Variables with no finite target values are omitted. The value is NaN
        for a variable with target values but no finite prediction values.
        Non-finite values are otherwise ignored, so a prediction with only
        some non-finite values gives a finite value.

        Values are taken to be uniformly distributed within each bin, so
        differences between the target and prediction within a bin are not
        seen. The value is too small when the bins are wide compared to the
        differences, for example if an extreme value in the prediction
        widens the bins until most of the target values are in one bin.
        If all target values are equal the normalization is a quarter of the
        bin width, so the value can be very large.
        """
        if self._histograms is None:
            raise ValueError("No data has been added to the histogram")
        i_target, i_prediction = _SOURCES.index("target"), _SOURCES.index("prediction")
        emd_norm = {}
        for name, histogram in self._histograms.items():
            counts = histogram.get_counts()
            target_counts = counts[i_target]
            if np.sum(target_counts) == 0:
                continue
            bin_edges = histogram.get_bin_edges()
            deviation = mean_absolute_deviation_from_median(target_counts, bin_edges)
            distance = earth_movers_distance(
                counts[i_prediction], target_counts, bin_edges
            )
            emd_norm[name] = distance / deviation
        return emd_norm

    def get_dataset(self) -> xr.Dataset:
        if self._histograms is None:
            raise ValueError("No data has been added to the histogram")
        data = {}
        for var_name, histogram in self._histograms.items():
            data[var_name] = xr.DataArray(
                histogram.get_counts(), dims=("source", "bin")
            )
            # the bin edges are the same for every source, and are repeated
            # for each source so that the dataset can also represent
            # histograms with bins that differ by source
            data[f"{var_name}_bin_edges"] = xr.DataArray(
                np.stack([histogram.get_bin_edges()] * len(_SOURCES)),
                dims=("source", "bin_edges"),
            )
        return xr.Dataset(data, coords={"source": list(_SOURCES)})


class ComparedDynamicTailsHistograms(ComparedDynamicHistograms):
    """ComparedDynamicHistograms with support for upper-tailed, lower-tailed,
    and two-tailed distribution metrics. By default, variables not in either list
    two_tailed_variables or left_tailed_variables are treated as upper-tailed.

    Percentiles values should be specified as the percentile of the upper tail.
    This class will automatically compute the complementary percentile for the
    lower tail.
    """

    def __init__(
        self,
        n_bins: int,
        percentiles: list[float] | None = None,
        compute_percentile_frac: bool = True,
        two_tailed_variables: list[str] | None = None,
        left_tailed_variables: list[str] | None = None,
        right_tailed_variables: list[str] | None = None,
        default_tail: Literal["upper", "lower", "both"] = "upper",
    ) -> None:
        super().__init__(
            n_bins=n_bins,
            percentiles=percentiles,
            compute_percentile_frac=compute_percentile_frac,
        )
        self._two_tailed_variables = two_tailed_variables or []
        self._left_tailed_variables = left_tailed_variables or []
        self._right_tailed_variables = right_tailed_variables or []
        self._default_tail = default_tail

    def _variable_distribution_tail(
        self, field_name: str
    ) -> Literal["upper", "lower", "both"]:
        if field_name in self._two_tailed_variables:
            return "both"
        if field_name in self._left_tailed_variables:
            return "lower"
        if field_name in self._right_tailed_variables:
            return "upper"
        return self._default_tail

    def _get_percentile_metrics_for_field(
        self, histogram: _Histogram, field_name: str
    ) -> dict[str, float]:
        tail = self._variable_distribution_tail(field_name)
        percentile_metrics: dict[str, float] = {}
        for p in self.percentiles:
            if tail in ["upper", "both"]:
                p_key = _format_percentile_for_metric_key(p, p)
                percentile_metrics[f"{p_key}th-percentile/{field_name}"] = quantile(
                    histogram.bin_edges, histogram.counts, p / 100.0
                )
            if tail in ["lower", "both"]:
                p_key = _format_percentile_for_metric_key(100.0 - p, p)
                percentile_metrics[f"{p_key}th-percentile/{field_name}"] = quantile(
                    histogram.bin_edges, histogram.counts, (100.0 - p) / 100.0
                )
        return percentile_metrics

    def get_wandb(
        self, percentile_variables: set[str] | None = None
    ) -> dict[str, float]:
        return_metrics: dict[str, matplotlib.figure.Figure | float] = {}
        target_metrics: dict[str, float] = {}

        for field_name, histograms in self._get_histograms().items():
            target = histograms["target"]
            prediction = histograms["prediction"]
            fig = self._plot_histogram(target, prediction)
            return_metrics[field_name] = fig
            plt.close(fig)
            emit_percentiles = (
                percentile_variables is None or field_name in percentile_variables
            )
            if emit_percentiles:
                return_metrics.update(
                    self._get_percentile_metrics_for_field(prediction, field_name)
                )

                if self._compute_percentile_frac:
                    target_metrics.update(
                        self._get_percentile_metrics_for_field(
                            target,
                            field_name,
                        )
                    )
        for key, value in target_metrics.items():
            return_metrics[f"prediction_frac_of_target/{key}"] = (
                return_metrics[key] / value
            )
        return return_metrics


def earth_movers_distance(
    counts_a: np.ndarray, counts_b: np.ndarray, bin_edges: np.ndarray
) -> float:
    """
    Earth mover's (Wasserstein-1) distance between two histograms on the same
    bins, which is the area between their cumulative distribution functions.

    Each histogram is normalized to a total probability of one, and its
    probability is taken to be uniformly distributed within each bin. This
    conserves the probability in every bin, and makes each cumulative
    distribution function linear within a bin, so the area between them is
    computed exactly.

    Args:
        counts_a: counts in each bin of the first histogram.
        counts_b: counts in each bin of the second histogram.
        bin_edges: edges of the bins, one longer than the counts.

    Returns:
        The distance, in the units of the bin edges. NaN if either histogram
        has no counts.
    """
    total_a, total_b = np.sum(counts_a), np.sum(counts_b)
    if total_a == 0 or total_b == 0:
        return float("nan")
    # difference of the cumulative distribution functions at each bin edge,
    # which varies linearly between edges
    difference = np.concatenate(
        [[0.0], np.cumsum(counts_a) / total_a - np.cumsum(counts_b) / total_b]
    )
    left, right = np.abs(difference[:-1]), np.abs(difference[1:])
    changes_sign = difference[:-1] * difference[1:] < 0
    # mean of the absolute value of a line across a bin, which where the line
    # crosses zero is the area of two triangles
    mean_abs_difference = np.where(
        changes_sign,
        (left**2 + right**2) / (2 * np.where(changes_sign, left + right, 1.0)),
        (left + right) / 2,
    )
    return float(np.sum(mean_abs_difference * np.diff(bin_edges)))


def mean_absolute_deviation_from_median(
    counts: np.ndarray, bin_edges: np.ndarray
) -> float:
    """
    Mean absolute difference between the values in a histogram and their
    median. This is the earth mover's distance between the histogram and
    a distribution with all of its probability at that median.

    As in earth_movers_distance, the probability in each bin is taken to be
    uniformly distributed within the bin.

    Args:
        counts: counts in each bin.
        bin_edges: edges of the bins, one longer than the counts.

    Returns:
        The mean absolute deviation, in the units of the bin edges. NaN if
        the histogram has no counts.
    """
    total = np.sum(counts)
    if total == 0:
        return float("nan")
    probability = counts / total
    median = quantile(bin_edges, counts, 0.5)
    left, right = bin_edges[:-1], bin_edges[1:]
    deviation = np.abs((left + right) / 2 - median)
    # within the bin containing the median, average the deviation over the
    # values on either side of the median
    i_median = np.clip(
        np.searchsorted(bin_edges, median, side="right") - 1, 0, len(counts) - 1
    )
    deviation[i_median] = (
        (median - left[i_median]) ** 2 + (right[i_median] - median) ** 2
    ) / (2 * (right[i_median] - left[i_median]))
    return float(np.sum(probability * deviation))


def _normalize_histogram(counts, bin_edges):
    """
    Normalize histogram counts so that the integral is 1.
    """
    bin_widths = np.diff(bin_edges)
    return counts / np.sum(counts * bin_widths)
