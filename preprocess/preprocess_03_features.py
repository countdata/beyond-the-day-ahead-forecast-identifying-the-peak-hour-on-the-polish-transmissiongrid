from pathlib import Path
import pandas as pd
import numpy as np
from datetime import date
from sklearn.preprocessing import OneHotEncoder

project_path = Path(__file__).resolve().parents[1]
model_path = project_path / "data" / "models"
model_path.mkdir(parents=True, exist_ok=True)


# ===============================================================================================
# 1. Read dataset
# ===============================================================================================


def dataloader(filename):
    df = pd.read_parquet(
        model_path / filename
    )

    return df


df = dataloader("dataset_thesis_polish_grid_preprocess_01.parquet")
df = df.copy()


# ===============================================================================================
# 1. Feature WeekendIdx
# Based on Fu et al. (2022)
# ===============================================================================================


def isWeekend(df):
    weekend = df.copy()
    weekend["is_weekend"] = (
        weekend["day_of_week"].isin([5, 6]).astype(int)
    )  # saturday equal weekday num 5, whilst sunday equals 6.

    return weekend


df = isWeekend(df)
df = df.copy()

# # ===============================================================================================
# # 2. Humidity: Bosen formula
# # ===============================================================================================


def humBosen(df, col_temp, col_dew):
    numerator_dew = 17.625 * np.array(df[col_dew])
    denominator_dew = 243.04 + np.array(df[col_dew])
    numerator_temp = 17.625 * np.array(df[col_temp])
    denominator_temp = 243.04 + np.array(df[col_temp])
    df["humidity"] = (
        np.exp((numerator_dew / denominator_dew) - (numerator_temp / denominator_temp))
        * 100
    )

    return df


df = humBosen(df, "temperature_c", "dewpoint_c")
df = df.copy()

# ===============================================================================================
# 3. Lag -24hours: temperature and forecast
# ===============================================================================================


def Lag24hours(df, col_temp, col_load, window_len):

    for i in range(1, window_len):
        # Forecast and temperature on t-1 till t-24.
        df[f"temp_m_{i}"] = df[col_temp].shift(i)
        df[f"load_m_{i}"] = df[col_load].shift(i)

    for i in range(1, window_len - 1):
        # Forecast and temperature on t+1 til t+23
        df[f"temp_p_{i}"] = df.groupby("local_date")[col_temp].shift(-i)
        df[f"load_p_{i}"] = df.groupby("local_date")[col_load].shift(-i)

    return df


df = Lag24hours(df, "temperature_c", "forecasted_load", 25)
df = df.copy()
# print(df[df["local_date"] == date(2016, 11, 29)])


# ===============================================================================================
# 6. Actual Load at the same day, 2 to 7 days back
# ===============================================================================================


def prevDays(df, col_load, col_date, col_hour):

    df["key"] = df[col_date].map(str) + df[col_hour].map(
        str
    )  # create a unique key with local_date en hour. This will be used to join back the result with the original df.

    for d in np.arange(2, 8, 1):
        df_temp = df[[col_load, col_date, col_hour]].copy()
        df_temp[f"key_{d}"] = (df_temp[col_date] + pd.Timedelta(days=d)).map(
            str
        ) + df_temp[col_hour].map(
            str
        )  # loop back in the calendar for 2 till 7 days.

        # drop redunant columns and rename acutal_load_x, where X is the day back.
        df_temp = df_temp.drop(columns=[col_date, col_hour])
        df_temp = df_temp.rename(columns={col_load: f"actual_load_{d}"})

        df = df.merge(
            df_temp, how="left", left_on="key", right_on=(f"key_{d}")
        )  # merge the dataframes back

    df = df.drop(columns=["key", "key_2", "key_3", "key_4", "key_5", "key_6", "key_7"])
    return df


df = prevDays(df, "actual_load", "local_date", "hour")


# ===============================================================================================
# 7. Rank actual_load previous day (D-2) and Forecasted Load (D)
# ===============================================================================================
def rankLoad(df, col_actual_load_d2, col_forecast_load_d):
    df = df.copy()

    # Rank of actual load for hour t in on D-2
    df["rank_load_prevDay"] = df.groupby("local_date")[col_actual_load_d2].rank(
        method="first", ascending=False
    )

    # Rank of forecast load for hour t on the operation day (D)
    df["rank_load_forecast"] = df.groupby("local_date")[col_forecast_load_d].rank(
        method="min", ascending=False
    )
    df[["rank_load_forecast", "rank_load_prevDay"]] = df[
        ["rank_load_forecast", "rank_load_prevDay"]
    ].fillna(0)
    df[["rank_load_forecast", "rank_load_prevDay"]] = df[
        ["rank_load_forecast", "rank_load_prevDay"]
    ].astype("int")
    return df


df = rankLoad(df, "actual_load_2", "forecasted_load")


# ===============================================================================================
# 8. Peak Hour - Actual load (D)
# ===============================================================================================
def rankActual(df, col_actual_load_dm1):
    df = df.copy()

    # Rank of actual load for hour t in on the day D, the label.
    df["rank_actual"] = df.groupby("local_date")[col_actual_load_dm1].rank(
        method="first", ascending=False
    )

    return df


df = rankActual(df, "actual_load")

# ===============================================================================================
# 9. OneHotEncoding: "rank_load_prevDay","rank_load_forecast"
# ===============================================================================================
df_onehot = df.copy()

rank_features = [
    "rank_load_prevDay",
    "rank_load_forecast",
]

encoder = OneHotEncoder(sparse_output=False, dtype="int")
encoded_data = encoder.fit_transform(df_onehot[rank_features])
encoded_df = pd.DataFrame(
    encoded_data, columns=encoder.get_feature_names_out(rank_features)
)
df_onehot = pd.concat([df.drop(columns=rank_features), encoded_df], axis=1)

# ===============================================================================================
# 10. Channel list
# ===============================================================================================

channel_list = (
    [
        "forecasted_load",
        "load_m_24",
        "actual_load_2",
        "actual_load_3",
        "actual_load_4",
        "actual_load_5",
        "actual_load_6",
        "actual_load_7",
        "is_weekend",
    ]

)


for prefix in ["rank_load_forecast", "rank_load_prevDay"]:
    for hour in range(1, 25):
        channel_list.append(f"{prefix}_{hour}")


weather_channels = ["temperature_c", "humidity", "temp_m_24"]

# ===============================================================================================
# 13. buildSequenceWindows: input windows for InceptionTime and the Transformer
# ===============================================================================================


def buildSequenceWindows(df, col_date, col_hour, channels, col_label):
    df = df.sort_values(by=[col_date, col_hour])

    # the channels
    days = int(len(df) / 24)
    num_channels = len(channels)
    windows = df[channels].to_numpy().reshape(days, 24, num_channels)

    # the actual peak hour labels
    labels = df[df[col_label] == 1.0][col_hour].to_numpy()

    # all the unique dates of the dateframe
    dates = df[df[col_label] == 1.0][col_date].to_numpy()

    return windows, labels, dates


windows, labels, dates = buildSequenceWindows(
    df_onehot, "local_date", "hour", channel_list + weather_channels, "rank_actual"
)


# ===============================================================================================
# 14. Save Pre Processed 02
# ===============================================================================================


def saveDataset(df, filename):
    df.to_parquet(filename, index=False)


saveDataset(
    df,
    model_path / "random_forest_data.parquet",
)

saveDataset(df, model_path / "dataset_thesis_polish_grid_preprocess_02.parquet")

# ===============================================================================================
# 15. Save Windows for IT and TF
# ===============================================================================================


def saveWindows(windows, labels, channels, dates, filename):
    np.savez(
        file=filename,
        windows=windows,
        labels=labels,
        dates=dates.astype("datetime64[D]"),
        channels=np.array(channels),
    )


saveWindows(
    windows,
    labels,
    channel_list + weather_channels,
    dates,
    model_path / "deeplearning_windows.npz",
)
