from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.colors import Colormap
from matplotlib.figure import Figure
from matplotlib.ticker import NullLocator

from fme.core.wandb import Image, WandB


def get_cmap_limits(data: np.ndarray, diverging=False) -> tuple[float, float]:
    vmin = np.nanmin(data)
    vmax = np.nanmax(data)
    if diverging:
        vmax = max(abs(vmin), abs(vmax))
        vmin = -vmax
    return vmin, vmax


def _is_healpix_data(data: np.ndarray) -> bool:
    return data.ndim == 3 and data.shape[0] == 12


def _roll_lon_by_n_pixels(data: np.ndarray, pixels: int = 5) -> np.ndarray:
    if _is_healpix_data(data):
        return data
    lon_dim = -1
    return np.roll(data, pixels, axis=lon_dim)


def plot_imshow(
    data: np.ndarray,
    vmin: float | None = None,
    vmax: float | None = None,
    cmap: str | Colormap | None = None,
    flip_lat: bool = True,
    roll_lon: bool = True,
    use_colorbar: bool = True,
    ax: plt.Axes | None = None,
) -> Figure:
    """Plot a 2D array using imshow, ensuring figure size is same as array size."""
    min_ = np.nanmin(data) if vmin is None else vmin
    max_ = np.nanmax(data) if vmax is None else vmax
    if roll_lon:
        data = _roll_lon_by_n_pixels(data)
    if _is_healpix_data(data):
        data = fold_healpix_data(data, fill_value=0.5 * (min_ + max_))
    if flip_lat:
        lat_dim = -2
        data = np.flip(data, axis=lat_dim)
    if use_colorbar:
        height, width = data.shape
        colorbar_width = max(1, int(0.025 * width))
        range_ = np.linspace(min_, max_, height)
        range_ = np.repeat(range_[:, np.newaxis], repeats=colorbar_width, axis=1)
        range_ = np.flipud(range_)  # wandb images start from top (and left)
        padding = np.zeros((height, colorbar_width)) + np.nan
        data = np.concatenate((data, padding, range_), axis=1)

    # make figure size (in pixels) be the same as array size
    figsize = np.array(data.T.shape) / plt.rcParams["figure.dpi"]
    if ax is None:
        fig = Figure(
            figsize=figsize
        )  # create directly for cleanup when it leaves scope
        ax = fig.add_axes([0, 0, 1, 1])
    else:
        fig = ax.figure
    ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_axis_off()
    return fig


def fold_healpix_data(data: np.ndarray, fill_value: float) -> np.ndarray:
    if not _is_healpix_data(data):
        raise ValueError(
            "first dimension must be 12 (face) for healpix data, "
            f"got shape {data.shape}"
        )
    # we want to panel the data like this, numbered by first dimension index
    # -----------------
    # |   |   |   |   |
    # |   |   |   |3  |
    # -----------------
    # |   |   |   |   |
    # |   |   |2  |7  |
    # -----------------
    # |   |   |   |   |
    # |   |1  |6  |10 |
    # -----------------
    # |   |   |   |   |
    # |0  |5  |9  |   |
    # -----------------
    # |   |   |   |   |
    # |4  |8  |   |   |
    # -----------------
    # |   |   |   |   |
    # |11 |   |   |   |
    # -----------------
    blank_panel = np.full_like(data[0], fill_value)
    panels = [
        [blank_panel, blank_panel, blank_panel, data[3]],
        [blank_panel, blank_panel, data[2], data[7]],
        [blank_panel, data[1], data[6], data[10]],
        [data[0], data[5], data[9], blank_panel],
        [data[4], data[8], blank_panel, blank_panel],
        [data[11], blank_panel, blank_panel, blank_panel],
    ]
    return np.concatenate([np.concatenate(row, axis=1) for row in panels], axis=0)


def fold_if_healpix_data(data: np.ndarray, fill_value: float) -> np.ndarray:
    if data.shape[0] == 12:
        return fold_healpix_data(data, fill_value)
    return data


def plot_paneled_data(
    data: list[list[np.ndarray]],
    diverging: bool,
    caption: str | None = None,
    roll_lon: bool = True,
    vmin: float | None = None,
    vmax: float | None = None,
) -> Image:
    """Plot a list of 2D data arrays in a paneled plot.

    Args:
        data: Rows of 2D panels to stitch into a single image.
        diverging: If True, use a diverging (RdBu_r) colormap; when the color
            limits are computed automatically they are also made symmetric
            about zero.
        caption: Caption to prepend to the auto-generated vmin/vmax caption.
        roll_lon: Whether to roll the longitude axis for display.
        vmin: Lower color limit. If None, computed from the data (the default,
            preserving the historical behavior). Provide both vmin and vmax to
            use a fixed range (e.g. for a metric with natural bounds).
        vmax: Upper color limit. If None, computed from the data.
    """
    if diverging:
        cmap = "RdBu_r"
    else:
        cmap = None
    if vmin is None or vmax is None:
        auto_vmin = np.inf
        auto_vmax = -np.inf
        for row in data:
            for arr in row:
                auto_vmin = min(auto_vmin, np.nanmin(arr))
                auto_vmax = max(auto_vmax, np.nanmax(arr))
        if diverging:
            auto_vmax = max(abs(auto_vmin), abs(auto_vmax))
            auto_vmin = -auto_vmax
        if auto_vmin > auto_vmax:  # occurs when all data is nan
            auto_vmin, auto_vmax = 0, 0
        if vmin is None:
            vmin = auto_vmin
        if vmax is None:
            vmax = auto_vmax
    if caption is not None:
        caption += " "
    else:
        caption = ""

    caption += f"vmin={vmin:.4g}, vmax={vmax:.4g}."

    if diverging:
        fill_value = 0.5 * (vmin + vmax)
    else:
        fill_value = vmin
    if roll_lon:
        data = [[_roll_lon_by_n_pixels(arr) for arr in row] for row in data]
    all_data = _stitch_data_panels(data, fill_value=fill_value)
    fig = plot_imshow(all_data, vmin=vmin, vmax=vmax, cmap=cmap, roll_lon=False)
    wandb = WandB.get_instance()
    wandb_image = wandb.Image(fig, caption=caption)
    plt.close(fig)

    return wandb_image


def _stitch_data_panels(data: list[list[np.ndarray]], fill_value) -> np.ndarray:
    for row in data:
        if len(row) != len(data[0]):
            raise ValueError("All rows must have the same number of panels.")
    data = [
        [fold_if_healpix_data(arr, fill_value=fill_value) for arr in row]
        for row in data
    ]
    n_rows = len(data)
    n_cols = len(data[0])
    for row in data:
        for arr in row:
            if arr.shape != data[0][0].shape:
                raise ValueError("All panels must have the same shape.")

    stitched_data = np.full(
        (
            n_rows * data[0][0].shape[0] + n_rows - 1,
            n_cols * data[0][0].shape[1] + n_cols - 1,
        ),
        fill_value=fill_value,
    )

    # iterate over rows backwards, as the image starts in the bottom left
    # and moves upwards
    for i, row in enumerate(reversed(data)):
        for j, arr in enumerate(row):
            start_row = i * (arr.shape[0] + 1)
            end_row = start_row + arr.shape[0]
            start_col = j * (arr.shape[1] + 1)
            end_col = start_col + arr.shape[1]
            stitched_data[start_row:end_row, start_col:end_col] = arr

    return stitched_data


def clamp_date_axis(ax: Any):
    """Pin an axes' x limits to the plotted data, for a matplotlib *date* axis.

    Matplotlib dates must lie between year 0001 and 9999, but autoscale pads the
    limits ~5% beyond the data. A long rollout starting near year 0001 therefore
    autoscales to a lower bound before year 0001 and raises when the figure is
    drawn. Setting the x margin to zero removes the padding, so the limits are
    exactly the range of the plotted dates.
    """
    ax.margins(x=0)


def plot_mean_and_samples(
    ax: Any,
    data: xr.DataArray,
    mean_label: str,
    color: str = "cornflowerblue",
    plot_samples: bool = True,
    time_series_dim: str = "year",
    sample_dim: str = "sample",
):
    if time_series_dim in data.dims:
        data.mean(sample_dim).plot(
            ax=ax, x=time_series_dim, label=mean_label, color=color
        )
    if time_series_dim in data.dims and plot_samples:
        for i_sample in range(data.sizes[sample_dim]):
            data.isel(sample=i_sample).plot(
                ax=ax,
                x=time_series_dim,
                color=color,
                alpha=0.4,
                linestyle="-.",
                marker="x",
            )


PERIOD_AXIS_TICKS_YEARS = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0)


def plot_power_spectrum_by_period(
    ax: Any,
    freqs_per_year: np.ndarray,
    power_by_sample: np.ndarray,
    mean_label: str,
    color: str = "cornflowerblue",
    plot_samples: bool = True,
):
    """Plot a variance-preserving power spectrum against period.

    The power spectral density is converted to power per octave, ``ln(2) * f *
    psd(f)``, so that area under the curve is proportional to variance on the
    logarithmic period axis used by :func:`format_period_axis`. Each sample is
    drawn as a faint line and their mean as a heavy one.

    Args:
        ax: The axes to plot on.
        freqs_per_year: Frequencies in cycles per year.
        power_by_sample: Power spectral density of shape (sample, frequency).
        mean_label: Legend label for the sample-mean line.
        color: Color for all lines.
        plot_samples: Whether to draw the individual samples.
    """
    resolved = freqs_per_year > 0.0
    periods = 1.0 / freqs_per_year[resolved]
    power_per_octave = (
        power_by_sample[:, resolved] * freqs_per_year[resolved] * np.log(2.0)
    )
    if plot_samples:
        for sample_power in power_per_octave:
            ax.plot(periods, sample_power, color=color, alpha=0.35, linewidth=0.75)
    ax.plot(
        periods,
        power_per_octave.mean(axis=0),
        color=color,
        label=mean_label,
        linewidth=2.0,
    )


def format_period_axis(
    ax: Any,
    max_period_years: float,
    min_period_years: float = 0.5,
):
    """Format an axes' x axis as a period in years on a log scale.

    The scale is base 10 even though the ticks are octaves, because wandb
    renders a logged figure by converting it to plotly, and plotly can only
    represent a base-10 log axis: given any other base it silently falls back
    to a linear axis, which would stop the power-per-octave curve being
    variance-preserving. The tick *placement* is unaffected by the base, so the
    figure still reads in octaves wherever it is drawn by matplotlib.
    """
    max_period_years = max(max_period_years, 2 * min_period_years)
    ax.set_xscale("log")
    ax.set_xlim(min_period_years, max_period_years)
    ticks = [
        tick
        for tick in PERIOD_AXIS_TICKS_YEARS
        if min_period_years <= tick <= max_period_years
    ]
    ax.set_xticks(ticks, labels=[f"{tick:.1f}" for tick in ticks])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Period [years]")
