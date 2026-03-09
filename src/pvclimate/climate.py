import pandas as pd
import numpy as np
import xarray as xr
import xsdba
import xgboost as xgb
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def _dqm_single_variable(
    ref_series: pd.Series,
    sim_series: pd.Series,
    train_start: str,
    train_end: str,
    kind: str,
    method: str = "EQM",  # "EQM" or "QDM"
    units: str = "",
) -> pd.Series:
    """
    Apply quantile-based bias correction on a single variable.
    method: "EQM" = EmpiricalQuantileMapping
            "QDM" = QuantileDeltaMapping (trend-preserving)
    """

    var_name = ref_series.name

    ref_xr = xr.DataArray(
        ref_series.values,
        coords={"time": ref_series.index},
        dims=["time"],
        name=var_name,
        attrs={"units": units},
    )

    sim_xr = xr.DataArray(
        sim_series.values,
        coords={"time": sim_series.index},
        dims=["time"],
        name=var_name,
        attrs={"units": units},
    )

    # Select training period
    ref_train = ref_xr.sel(time=slice(train_start, train_end))
    hist_train = sim_xr.sel(time=slice(train_start, train_end))

    # Align times
    ref_train, hist_train = xr.align(ref_train, hist_train, join="inner")

    # Train chosen bias correction method
    if method.upper() == "QDM":
        dqm = xsdba.QuantileDeltaMapping.train(
            ref=ref_train,
            hist=hist_train,
            group="time.month",
            nquantiles=min(50, len(ref_train)),
            kind=kind,
        )
    else:  # default to EQM
        dqm = xsdba.EmpiricalQuantileMapping.train(
            ref=ref_train,
            hist=hist_train,
            group="time.month",
            nquantiles=min(50, len(ref_train)),
            kind=kind,
        )

    # Apply correction to full series
    corrected_series = dqm.adjust(sim_xr)

    return pd.Series(corrected_series.values, index=sim_series.index, name=var_name)


def bias_correct_cmip6(
    era5: pd.DataFrame,
    cmip6: pd.DataFrame,
    train_start: str,
    train_end: str,
    test_start: str,
    test_end: str,
) -> pd.DataFrame:
    """
    Apply DQM bias correction on CMIP6 using ERA5 as reference.
    Returns full corrected time series and prints metrics for training and test periods.
    Only variables present in both datasets are corrected; others are left untouched.
    """

    # Resample ERA5 daily
    era5_daily = pd.DataFrame(
        {
            "ghi": era5["ghi"].resample("1D").mean(),
            "temp_air": era5["temp_air"].resample("1D").mean(),
            "wind_speed": era5["wind_speed"].resample("1D").mean(),
            "precipitation": era5["precipitation"].resample("1D").sum(),
        }
    )

    # Align indexes
    era5_daily.index = pd.to_datetime(era5_daily.index).normalize()
    era5_daily.index = era5_daily.index.tz_localize(None)
    cmip6.index = pd.to_datetime(cmip6.index).normalize()
    cmip6.index = cmip6.index.tz_localize(None)
    era5_daily.index.name = "time"
    cmip6.index.name = "time"

    # duplicate code to remove later
    cmip6 = cmip6.rename(columns={"wind_speed_10m": "wind_speed"})

    def remove_leap_day(df):
        return df[~((df.index.month == 2) & (df.index.day == 29))]

    era5_daily = remove_leap_day(era5_daily)
    cmip6 = remove_leap_day(cmip6)

    # Find variables to correct (intersection)
    variables_to_correct = list(set(era5_daily.columns).intersection(cmip6.columns))
    print("Variables for quantile mapping:", variables_to_correct)

    # Correction rules
    correction_kind = {
        "temp_air": "+",
        "ghi": "*",
        "wind_speed": "*",
        "precipitation": "*",
    }
    units = {
        "temp_air": "degC",
        "ghi": "W/m2",
        "wind_speed": "m/s",
        "precipitation": "mm/day",
    }

    corrected_dict = {}

    # Apply DQM only on overlapping variables
    for var in variables_to_correct:
        kind = correction_kind.get(var, "*")
        corrected_dict[var] = _dqm_single_variable(
            ref_series=era5_daily[var],
            sim_series=cmip6[var],
            train_start=train_start,
            train_end=train_end,
            kind=kind,
            units=units.get(var, ""),
            method="QDM",
        )

    corrected_df = pd.DataFrame(corrected_dict)

    # Add untouched variables from CMIP6
    for var in cmip6.columns.difference(corrected_df.columns):
        corrected_df[var] = cmip6[var]

    # -----------------------------
    # Evaluation metrics
    # -----------------------------
    for period, (start, end) in {
        "Training": (train_start, train_end),
        "Test": (test_start, test_end),
    }.items():
        print(f"\n=== {period} period metrics ===")
        for var in variables_to_correct:
            y_true = era5_daily[var].loc[start:end]
            y_pred = corrected_df[var].loc[y_true.index]
            df_eval = pd.concat([y_true, y_pred], axis=1).dropna()
            df_eval.columns = ["true", "pred"]
            y_true = df_eval["true"]
            y_pred = df_eval["pred"]
            r2 = r2_score(y_true, y_pred)
            rmse = np.sqrt(mean_squared_error(y_true, y_pred))
            mae = mean_absolute_error(y_true, y_pred)
            if np.var(y_true) < 1e-5:
                print(f"{var}: RMSE={rmse:.3f}, MAE={mae:.3f} (R² not meaningful)")
            else:
                print(f"{var}: R²={r2:.3f}, RMSE={rmse:.3f}, MAE={mae:.3f}")

    return corrected_df


def downscale_cmip6_hourly(
    cmip6_daily: pd.DataFrame,
    pvgis_hourly: pd.DataFrame,
    start_train: str = "1980-01-01",
    end_train: str = "2014-12-31",
    start_val: str = "2015-01-01",
    end_val: str = "2025-12-31",
    save_path: str | None = None,
) -> pd.DataFrame:
    """
    Train ML temporal downscaler (XGBoost) to map daily CMIP6 to hourly
    GHI, temperature, and wind speed.

    Parameters
    ----------
    cmip6_daily : pd.DataFrame
        Debiased daily CMIP6 climate data with columns ['ghi','temp_air','wind_speed','precipitation','cloud_coverage']
    pvgis_hourly : pd.DataFrame
        Hourly PVGIS data with columns ['ghi','temp_air','wind_speed','poa_direct','poa_sky_diffuse','solar_elevation']
    start_train, end_train : str
        Training period (YYYY-MM-DD)
    start_val, end_val : str
        Validation period (YYYY-MM-DD)
    future_start_year : int
        Start year for future hourly predictions
    save_path : str | None
        Optional CSV path to save future hourly predictions

    Returns
    -------
    pd.DataFrame
        Hourly predictions for ['ghi','temp_air','wind_speed'].
    """

    # ------------------------------
    # Preprocessing
    # ------------------------------
    cmip6_daily = cmip6_daily.copy()
    cmip6_daily.index = pd.to_datetime(cmip6_daily.index).tz_localize(None)

    pvgis_hourly = pvgis_hourly.copy()
    pvgis_hourly.index = pd.to_datetime(pvgis_hourly.index).tz_localize(None)

    # Upsample daily CMIP6 to hourly
    cmip6_upsampled = cmip6_daily.resample("h").ffill()

    # ------------------------------
    # Feature engineering
    # ------------------------------
    X = pd.DataFrame(
        {
            "ghi_daily_energy": cmip6_upsampled["ghi"].values * 24,
            "temp_daily": cmip6_upsampled["temp_air"].values,
            "wind_daily": cmip6_upsampled["wind_speed"].values,
            "precipitation": cmip6_upsampled["precipitation"].values,
            "cloud_coverage": cmip6_upsampled["cloud_coverage"].values,
            "hour": cmip6_upsampled.index.hour,
            "sin_doy": np.sin(2 * np.pi * cmip6_upsampled.index.dayofyear / 365),
            "cos_doy": np.cos(2 * np.pi * cmip6_upsampled.index.dayofyear / 365),
        },
        index=cmip6_upsampled.index,
    )

    # ------------------------------
    # Targets: hourly fractions / anomalies
    # ------------------------------
    pvgis_hourly["ghi_daily"] = pvgis_hourly["ghi"].resample("D").transform("sum")
    pvgis_hourly["temp_daily"] = (
        pvgis_hourly["temp_air"].resample("D").transform("mean")
    )
    pvgis_hourly["wind_daily"] = (
        pvgis_hourly["wind_speed"].resample("D").transform("mean")
    )

    # Keep only positive GHI for solar daytime
    pvgis_hourly = pvgis_hourly[pvgis_hourly["ghi_daily"] > 0]

    y = pd.DataFrame(
        {
            "ghi_frac": pvgis_hourly["ghi"] / pvgis_hourly["ghi_daily"],
            "temp_anom": pvgis_hourly["temp_air"] - pvgis_hourly["temp_daily"],
            "wind_anom": pvgis_hourly["wind_speed"] - pvgis_hourly["wind_daily"],
        },
        index=pvgis_hourly.index,
    )

    # ------------------------------
    # Train / validation split
    # ------------------------------
    overlap_index = pvgis_hourly.index.intersection(X.index)
    X_past = X.loc[overlap_index]
    y_past = y.loc[overlap_index]

    train_mask = (X_past.index >= start_train) & (X_past.index <= end_train)
    val_mask = (X_past.index >= start_val) & (X_past.index <= end_val)

    X_train = X_past.loc[train_mask]
    y_train = y_past.loc[train_mask]
    X_val = X_past.loc[val_mask]
    y_val = pvgis_hourly.loc[val_mask]  # keep orginal columns

    # ------------------------------
    # Train multi-output XGBoost
    # ------------------------------
    y_train_multi = y_train[["ghi_frac", "temp_anom", "wind_anom"]].values
    model = xgb.XGBRegressor(
        n_estimators=300,
        max_depth=10,
        learning_rate=0.05,
        objective="reg:squarederror",
        random_state=42,
    )
    model.fit(X_train, y_train_multi)

    # ------------------------------
    # Validation metrics
    # ------------------------------
    y_pred_multi = model.predict(X_val)

    y_pred = pd.DataFrame(
        y_pred_multi,
        columns=["ghi_frac", "temp_anom", "wind_anom"],
        index=X_val.index,
    )

    # Physical constraints
    y_pred["ghi_frac"] = y_pred["ghi_frac"].clip(0, 1)
    y_pred["ghi_frac"] = (
        y_pred["ghi_frac"].groupby(y_pred.index.date).transform(lambda x: x / x.sum())
    )

    # Reconstruct variables
    y_pred["ghi"] = y_pred["ghi_frac"] * X_val["ghi_daily_energy"]
    y_pred["temp_air"] = y_pred["temp_anom"] + X_val["temp_daily"]
    y_pred["wind_speed"] = y_pred["wind_anom"] + X_val["wind_daily"]

    # ------------------------------
    # Metrics
    # ------------------------------
    for var in ["ghi", "temp_air", "wind_speed"]:

        df_eval = pd.concat([y_val[var], y_pred[var]], axis=1)
        df_eval.columns = ["y_true", "y_pred"]

        # Remove NaNs
        df_eval = df_eval.dropna()

        if len(df_eval) == 0:
            print(f"{var}: No valid samples")
            continue

        rmse = np.sqrt(mean_squared_error(df_eval["y_true"], df_eval["y_pred"]))

        if np.var(df_eval["y_true"]) < 1e-8:
            print(f"{var}: RMSE={rmse:.4f} (R² not meaningful)")
        else:
            r2 = r2_score(df_eval["y_true"], df_eval["y_pred"])
            print(f"{var}: RMSE={rmse:.4f}, R²={r2:.3f}")

    # ------------------------------
    # Future hourly predictions
    # ------------------------------

    future_hourly_pred = pd.DataFrame(
        model.predict(X),
        columns=["ghi_frac", "temp_anom", "wind_anom"],
        index=X.index,
    )
    future_hourly_pred["ghi_frac"] = future_hourly_pred["ghi_frac"].clip(0, 1)
    future_hourly_pred["ghi_frac"] = (
        future_hourly_pred["ghi_frac"]
        .groupby(future_hourly_pred.index.date)
        .transform(lambda x: x / x.sum())
    )
    future_hourly_pred["ghi"] = (
        future_hourly_pred["ghi_frac"] * X["ghi_daily_energy"].values
    )
    future_hourly_pred["temp_air"] = (
        future_hourly_pred["temp_anom"] + X["temp_daily"].values
    )
    future_hourly_pred["wind_speed"] = (
        future_hourly_pred["wind_anom"] + X["wind_daily"].values
    )

    future_hourly_pred = future_hourly_pred[["ghi", "temp_air", "wind_speed"]]
    future_hourly_pred["ghi"] = future_hourly_pred["ghi"].clip(lower=0)

    if save_path:
        future_hourly_pred.to_csv(save_path)

    return future_hourly_pred
