import os
import numpy as np
import pandas as pd
import pvlib
from pvlib.iotools import get_pvgis_hourly
import xarray as xr
from dask.diagnostics import ProgressBar

CMIP6_MODELS = {
    "CMCC-CM2-SR5": {
        "historical": "https://data.earthdatahub.destine.eu/cmip6/CMCC-CM2-SR5-historical-r1i1p1f1-day-gn-v0.zarr",
        "scenario": "https://data.earthdatahub.destine.eu/cmip6/CMCC-CM2-SR5-ScenarioMIP-r1i1p1f1-day-gn-v0.zarr",
    },
    "MPI-ESM1-2-HR": {
        "historical": "https://data.earthdatahub.destine.eu/cmip6/DKRZ-MPI-ESM1-2-HR-historical-r1i1p1f1-day-gn-v0.zarr",
        "scenario": "https://data.earthdatahub.destine.eu/cmip6/DKRZ-MPI-ESM1-2-HR-ScenarioMIP-r1i1p1f1-day-gn-v0.zarr",
    },
    "EC-Earth3-CC": {
        "historical": "https://data.earthdatahub.destine.eu/cmip6/EC-Earth3-CC-historical-r1i1p1f1-day-gr-v0.zarr",
        "scenario": "https://data.earthdatahub.destine.eu/cmip6/EC-Earth3-CC-ScenarioMIP-r1i1p1f1-day-gr-v0.zarr",
    },
    "IPSL-CM6A-LR": {
        "historical": "https://data.earthdatahub.destine.eu/cmip6/IPSL-CM6A-LR-historical-r1i1p1f1-day-gr-v0.zarr",
        "scenario": "https://data.earthdatahub.destine.eu/cmip6/IPSL-CM6A-LR-ScenarioMIP-r1i1p1f1-day-gr-v0.zarr",
    },
    "CESM2": {
        "historical": "https://data.earthdatahub.destine.eu/cmip6/NCAR-CESM2-historical-r1i1p1f1-day-gn-v0.zarr",
        "scenario": "https://data.earthdatahub.destine.eu/cmip6/NCAR-CESM2-ScenarioMIP-r10i1p1f1-day-gn-v0.zarr",
    },
    "NorESM2-MM": {
        "historical": "https://data.earthdatahub.destine.eu/cmip6/NCC-NorESM2-MM-historical-r1i1p1f1-day-gn-v0.zarr",
        "scenario": "https://data.earthdatahub.destine.eu/cmip6/NCC-NorESM2-MM-ScenarioMIP-r1i1p1f1-day-gn-v0.zarr",
    },
}


def get_era5_timeseries(latitude, longitude, start, end, api_key, cache_path=None):
    """
    Retrieve ERA5 hourly time series.
    If cache_path exists, load from CSV instead of downloading.
    """
    if cache_path and os.path.exists(cache_path):
        print(f"📂 Loading ERA5 from {cache_path}")
        era5 = pd.read_csv(cache_path, index_col="time", parse_dates=True)
        return era5

    print("⏳ Downloading ERA5 data...")
    variables = [
        "2m_temperature",
        "surface_solar_radiation_downwards",
        "2m_dewpoint_temperature",
        "10m_u_component_of_wind",
        "10m_v_component_of_wind",
        "total_precipitation",
    ]

    data = pvlib.iotools.get_era5(
        latitude,
        longitude,
        start,
        end,
        variables,
        api_key,
        map_variables=True,
        timeout=60,
        url="https://cds.climate.copernicus.eu/api/retrieve/v1/",
    )
    era5 = data[0]

    era5 = era5.rename_axis(index={"valid_time": "time"})

    # Compute wind speed and relative humidity
    era5["wind_speed"] = np.sqrt(era5["u10"] ** 2 + era5["v10"] ** 2)
    era5["relative_humidity"] = pvlib.atmosphere.rh_from_tdew(
        era5["temp_air"], era5["temp_dew"]
    )

    era5 = era5[~((era5.index.month == 2) & (era5.index.day == 29))]
    if cache_path:
        era5.to_csv(cache_path)

    return era5


def get_pvgis_timeseries(
    latitude, longitude, start, end, usehorizon=True, cache_path=None
):
    """
    Retrieve hourly PVGIS data. Uses cache if available.
    """
    if cache_path and os.path.exists(cache_path):
        print(f"📂 Loading PVGIS data from {cache_path}")
        return pd.read_csv(cache_path, index_col="time", parse_dates=True)

    print("⏳ Downloading PVGIS data...")
    data, _ = get_pvgis_hourly(
        latitude,
        longitude,
        start=start,
        end=end,
        usehorizon=usehorizon,
        map_variables=True,
    )

    data.index = data.index - pd.Timedelta(minutes=10)

    data = data.rename({"poa_sky_diffuse": "dhi"}, axis=1)
    data["ghi"] = data["poa_direct"] + data["dhi"]

    solar_elev_rad = np.radians(data["solar_elevation"])
    data["dni"] = np.where(
        data["solar_elevation"] > 0,
        data["poa_direct"] / np.sin(solar_elev_rad),
        0.0,
    )

    data = data[~((data.index.month == 2) & (data.index.day == 29))]
    if cache_path:
        data.to_csv(cache_path)

    return data


def get_cmip6_timeseries(
    latitude,
    longitude,
    start,
    end,
    model="MPI-ESM1-2-HR",
    scenario="ssp245",
    cache_path=None,
):
    """
    Retrieve CMIP6 daily data. Uses cache if available.
    """
    if cache_path and os.path.exists(cache_path):
        print(f"📂 Loading CMIP6 from {cache_path}")
        return pd.read_csv(cache_path, index_col="time", parse_dates=True)

    print(f"⏳ Downloading CMIP6 ({model}, {scenario})...")

    if model not in CMIP6_MODELS:
        raise ValueError(f"Unknown CMIP6 model: {model}")

    urls = CMIP6_MODELS[model]
    past = xr.open_dataset(
        urls["historical"],
        engine="zarr",
        chunks={},
        storage_options={"client_kwargs": {"trust_env": True}},
        zarr_format=3,
    )
    future = xr.open_dataset(
        urls["scenario"],
        engine="zarr",
        chunks={},
        storage_options={"client_kwargs": {"trust_env": True}},
        zarr_format=3,
    )
    future = future.sel(experiment_id=scenario)

    variables = ["rsds", "tas", "sfcWind", "pr", "clt"]
    past = past[variables]
    future = future[variables]

    past_point = past.sel(lat=latitude, lon=longitude, method="nearest")
    future_point = future.sel(lat=latitude, lon=longitude, method="nearest")

    drop_static = ["areacella", "sftlf"]
    past_point = past_point.drop_vars(drop_static, errors="ignore")
    future_point = future_point.drop_vars(drop_static, errors="ignore")

    past_point = past_point.sel(time=slice(start, end))
    future_point = future_point.sel(time=slice(start, end))

    with ProgressBar():
        past_point = past_point.compute()
        future_point = future_point.compute()

    ds = xr.concat([past_point, future_point], dim="time").sortby("time")
    df = ds.to_dataframe()

    df = df.rename(
        columns={
            "rsds": "ghi",
            "tas": "temp_air",
            "sfcWind": "wind_speed",
            "pr": "precipitation",
            "clt": "cloud_coverage",
        }
    )

    df["temp_air"] = df["temp_air"] - 273.15
    df["precipitation"] = df["precipitation"] * 86400

    df.index = df.index.normalize()

    df = df[~((df.index.month == 2) & (df.index.day == 29))]

    if cache_path:
        df.to_csv(cache_path)

    return df
