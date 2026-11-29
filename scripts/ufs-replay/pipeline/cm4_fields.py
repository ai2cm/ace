"""The four CM4-recipe ocean fields the UFS replay does not provide.

SamudrACE's CM4 variable set includes the geothermal heat flux (``hfgeou``),
the sea-ice salt flux (``sfdsi``) and the sea-ice velocities (``UI``, ``VI``).
A UFS store that a CM4-pretrained ocean is fine-tuned on needs them as
placeholders: ``hfgeou`` is the CM4 map (the stores share the grid), the other
three are zero over ocean and NaN over land.
"""

import numpy as np
import xarray as xr

CM4_OCEAN = "gs://vcm-ml-intermediate/2026-07-15-om4-picontrol-1deg-ocean-5daily.zarr"
ZERO_FIELDS = (
    ("sfdsi", "sea ice salt flux"),
    ("UI", "sea ice x velocity"),
    ("VI", "sea ice y velocity"),
)


def load_cm4_hfgeou(cm4_ocean: str = CM4_OCEAN) -> xr.DataArray:
    if cm4_ocean.startswith("gs://"):
        import gcsfs

        store = gcsfs.GCSFileSystem().get_mapper(cm4_ocean)
    else:
        store = cm4_ocean
    return xr.open_zarr(store, consolidated=False)["hfgeou"].load()


def add_cm4_fields(
    ds: xr.Dataset, hfgeou: xr.DataArray, source: str = CM4_OCEAN
) -> xr.Dataset:
    """Return ``ds`` with hfgeou, sfdsi, UI and VI added.

    ``ds`` needs ``deptho`` (ocean mask of the static field) and
    ``sea_ice_volume`` (time-varying ocean mask and shape of the zero fields).
    """
    if not (
        np.allclose(hfgeou.lat.values, ds.lat.values)
        and np.allclose(hfgeou.lon.values, ds.lon.values)
    ):
        raise ValueError("the CM4 store and the UFS store are on different grids")
    ds = ds.copy()
    ds["hfgeou"] = (
        hfgeou.reset_coords(drop=True)
        .assign_coords(lat=ds.lat, lon=ds.lon)
        .where(np.isfinite(ds["deptho"].values))
        .assign_attrs(
            long_name="Geothermal heat flux (CM4 map, same grid)",
            units="W m-2",
            source=source,
        )
    )
    for name, long_name in ZERO_FIELDS:
        ds[name] = (
            xr.zeros_like(ds["sea_ice_volume"])
            .where(ds["sea_ice_volume"].notnull())
            .astype("float32")
            .assign_attrs(long_name=f"{long_name} (not in UFS replay; zero)", units="")
        )
    return ds
