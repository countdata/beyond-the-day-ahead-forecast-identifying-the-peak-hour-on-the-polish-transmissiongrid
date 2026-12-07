from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

project_path = Path(__file__).resolve().parents[1]
model_path = project_path / "data" / "models"
model_path.mkdir(parents=True, exist_ok=True)


# ===============================================================================================
# Dataset: from the raw sources to one file
# ===============================================================================================

# ---------------------------------------------------------------------------------------------------------------------
# === Load data ===
# ---------------------------------------------------------------------------------------------------------------------


def dataloader(filename):
    df = pd.read_parquet(
        project_path / "data" / "merged" / filename
    )
    df = df.reset_index(drop=False)
    return df


actual = dataloader("load_actual.parquet")
forecast = dataloader("load_forecast.parquet")
weather = dataloader("era5_poland_hourly_gadm.parquet")


# ---------------------------------------------------------------------------------------------------------------------
# === rename cols ===
# ---------------------------------------------------------------------------------------------------------------------


def renameCols(df, name):
    if name == "actual" or name == "forecast":
        return df.rename(
            columns={
                "index": "datetime",
                "Actual Load": "actual_load",
                "Forecasted Load": "forecasted_load",
            }
        )
    elif name == "weather":
        return df.rename(columns={"valid_time": "datetime"})
    else:
        return None  # return none to flag typo or smt else.


actual = renameCols(actual, "actual")
forecast = renameCols(forecast, "forecast")
weather = renameCols(weather, "weather")

# ---------------------------------------------------------------------------------------------------------------------
# === Align dataset to the research period ===
# 1) Weather datetime has no timestamp--> Localize weather dataframe to UTC
# 2) Fit de data to period: 01-12-2015 to 01-12-2023.
# ---------------------------------------------------------------------------------------------------------------------


## 1) set weather col timezone to UTC.
def localizeUtc(df, col):
    df[col] = df[col].dt.tz_localize("UTC")
    return df


weather = localizeUtc(weather, "datetime")


## 2) Function that aligns the dataset to the period between: 01-12-2015 and 01-12-2023.
def datasetRange(df, col, start, end):
    return df[(df[col] >= start) & (df[col] < end)]


start = pd.Timestamp(
    "2015-12-01 00:00", tz="Europe/Warsaw"
)  # set clock on european time
end = pd.Timestamp("2023-12-01 00:00", tz="Europe/Warsaw")  # set clock on european time

actual = datasetRange(actual, "datetime", start, end)
forecast = datasetRange(forecast, "datetime", start, end)
weather = datasetRange(
    weather,
    "datetime",
    # weather is in UTC, so the boundaries (defined in CET/CEST) are converted
    # to UTC to compare within the same timezone
    start.tz_convert("UTC"),
    end.tz_convert("UTC"),
)


# ---------------------------------------------------------------------------------------------------------------------
# === Merge datasets ===
# Renaming of datetime "UTC" to "utc_datetime" and datetime "Europe/Warsaw" to local_datetime.
# ---------------------------------------------------------------------------------------------------------------------


def mergeDatasets(forecast, actual, weather):
    forecast["datetime"] = forecast["datetime"].dt.tz_convert(
        "UTC"
    )  # convert actual to UTC tz
    actual["datetime"] = actual["datetime"].dt.tz_convert(
        "UTC"
    )  # convert forecast to UTC

    df_load_weather = (forecast.merge(actual, how="left", on="datetime")).merge(
        weather, how="left", on="datetime"
    )

    df_load_weather["local_datetime"] = df_load_weather["datetime"].dt.tz_convert(
        "Europe/Warsaw"
    )

    df_final = df_load_weather.rename(
        columns={"datetime": "utc_datetime"}
    )  # rname merged column datetime to utc_datetime

    # rearrange columns.
    df_final = df_final[
        [
            "utc_datetime",
            "local_datetime",
            "forecasted_load",
            "temperature_c",
            "dewpoint_c",
            "actual_load",
        ]
    ]
    return df_final


df_final = mergeDatasets(forecast, actual, weather)


# ---------------------------------------------------------------------------------------------------------------------
# === Create time related features ===
# ---------------------------------------------------------------------------------------------------------------------


def timeVariables(df, col_local):
    iso = df[col_local].dt.isocalendar()
    df["local_date"] = df[col_local].dt.date
    df["hour"] = df[col_local].dt.hour
    df["day_name"] = df[col_local].dt.day_name()
    df["day_of_week"] = df[col_local].dt.dayofweek.astype("int8")
    df["week"] = iso["week"].astype("int8")
    df["day_month"] = df[col_local].dt.day
    df["month_num"] = df[col_local].dt.month.astype("int8")
    df["year"] = df[col_local].dt.year

    return df


df_final = timeVariables(df_final, "local_datetime")

# # ---------------------------------------------------------------------------------------------------------------------
# # === Test newly merged DataFrame ===
# # The code below test on sanity of the created dataset.

# # Number of days (01-12-2015/01-12-2023): 2922 * 24 = 70128
# # Min and Max on:
# #   * [utc_datetime]: Min= "2015-11-30 23:00" & Max= "2023-11-30 22:00" -->  both edges should have one hour earlier than local_datetime
# #   * [local_datetime]: Min = "2015-12-01 00:00" & Max = "2023-12-01 23:00"
# # Check on NaNs
# # local_date column will have 8x a day of 23hours and of 25hour, as a result of CET/CEST change.
# # ---------------------------------------------------------------------------------------------------------------------

# # === Save dataframe to csv file ===


def saveDataset(df, filename):
    df.to_parquet(filename, index=False)


saveDataset(
    df_final,
    model_path / "dataset_thesis_polish_grid.parquet",
)
