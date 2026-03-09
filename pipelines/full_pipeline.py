import pandas as pd
import time
from pathlib import Path
from pvclimate import io, climate
import os
from dotenv import load_dotenv

load_dotenv()

# ------------------------------
# 1️⃣ PARAMETERS
# ------------------------------
latitude = 43.53
longitude = 5.43

model = "MPI-ESM1-2-HR"
# model = "NorESM2-MM"
scenario = "ssp245"

api_key = os.getenv("CDS_API_KEY")

# Data folder
DATA_DIR = Path("Data")
DATA_DIR.mkdir(exist_ok=True)

# ------------------------------
# 2️⃣ ERA5 HOURLY
# ------------------------------
print("⏳ Step 2: ERA5 hourly")
t0 = time.time()

era5_hourly_path = DATA_DIR / f"era5_hourly_{latitude}_{longitude}_1980_2023.csv"


start = "1980-01-01"
end = "2025-12-31"


era5_hourly = io.get_era5_timeseries(
    latitude=latitude,
    longitude=longitude,
    start=start,
    end=end,
    api_key=api_key,
    cache_path=era5_hourly_path,
)

era5_hourly.index = pd.to_datetime(era5_hourly.index).tz_localize(None)

print(f"✅ Done ({time.time()-t0:.1f}s)")

# ------------------------------
# 3️⃣ ERA5 DAILY
# ------------------------------
print("⏳ Step 3: ERA5 daily")

era5_daily = pd.DataFrame(
    {
        "ghi": era5_hourly["ghi"].resample("D").mean(),
        "temp_air": era5_hourly["temp_air"].resample("D").mean(),
        "wind_speed": era5_hourly["wind_speed"].resample("D").mean(),
        "precipitation": era5_hourly["precipitation"].resample("D").sum(),
    }
)

era5_daily_path = DATA_DIR / f"era5_daily_{latitude}_{longitude}_1980_2023.csv"
era5_daily.to_csv(era5_daily_path)

print("✅ ERA5 daily saved")

# ------------------------------
# 4️⃣ CMIP6 DAILY
# ------------------------------
print("⏳ Step 4: CMIP6 daily")
t0 = time.time()

start = "1980-01-01"
end = "2080-12-31"

cmip6_raw_path = (
    DATA_DIR / f"cmip6_raw_{model}_{scenario}_{latitude}_{longitude}_1980_2023.csv"
)

cmip6_daily = io.get_cmip6_timeseries(
    latitude=latitude,
    longitude=longitude,
    start=start,
    end=end,
    model=model,
    scenario=scenario,
    cache_path=cmip6_raw_path,
)
cmip6_daily.index = cmip6_daily.index.tz_localize(None)
cmip6_daily = cmip6_daily.asfreq("D")

print(f"✅ Done ({time.time()-t0:.1f}s)")

# ------------------------------
# 5️⃣ BIAS CORRECTION
# ------------------------------
print("⏳ Step 5: Quantile mapping")

train_start = "1980-01-01"
train_end = "2014-12-31"

val_start = "2015-01-01"
val_end = "2023-12-31"

cmip6_corrected = climate.bias_correct_cmip6(
    era5=era5_daily,
    cmip6=cmip6_daily,
    train_start=train_start,
    train_end=train_end,
    test_start=val_start,
    test_end=val_end,
)

cmip6_corrected_path = (
    DATA_DIR
    / f"cmip6_bias_corrected_{model}_{scenario}_{latitude}_{longitude}_1980_2023.csv"
)
cmip6_corrected.to_csv(cmip6_corrected_path)

print("✅ Bias corrected CMIP6 saved")

# ------------------------------
# 6️⃣ PVGIS HOURLY
# ------------------------------
print("⏳ Step 6: PVGIS hourly")
t0 = time.time()

pvgis_path = DATA_DIR / f"pvgis_hourly_{latitude}_{longitude}_2005_2023.csv"

pvgis_hourly = io.get_pvgis_timeseries(
    latitude=latitude,
    longitude=longitude,
    start=2005,
    end=2023,
    cache_path=pvgis_path,
)

pvgis_hourly.index = pd.to_datetime(pvgis_hourly.index).tz_localize(None)

print(f"✅ Done ({time.time()-t0:.1f}s)")

# ------------------------------
# 7️⃣ TEMPORAL DOWNSCALING
# ------------------------------
print("⏳ Step 7: Downscaling to hourly")

downscale_train_start = "2005-01-01"
downscale_train_end = "2014-12-31"

downscale_val_start = "2015-01-01"
downscale_val_end = "2023-12-31"

t0 = time.time()

future_hourly = climate.downscale_cmip6_hourly(
    cmip6_daily=cmip6_corrected,
    pvgis_hourly=pvgis_hourly,
    start_train=downscale_train_start,
    end_train=downscale_train_end,
    start_val=downscale_val_start,
    end_val=downscale_val_end,
)

print(f"✅ Done ({time.time()-t0:.1f}s)")

# ------------------------------
# 8️⃣ SAVE FINAL HOURLY CLIMATE
# ------------------------------
future_hourly_path = (
    DATA_DIR / f"cmip6_hourly_downscaled_{model}_{scenario}_{latitude}_{longitude}.csv"
)

future_hourly.to_csv(future_hourly_path)

print("✅ Final hourly CMIP6 climate saved")

print("\nPreview:")
print(future_hourly.head())
