from pathlib import Path
import pandas as pd
import numpy as np
from datetime import date


project_path = Path(__file__).resolve().parents[1]
model_path = project_path / "data" / "models"
model_path.mkdir(parents=True, exist_ok=True)


# ===============================================================================================
# 1. Read dataset
# ===============================================================================================
# NOTE: CSV is fixed again
def dataloader(filename):
    df = pd.read_parquet(
        model_path / filename
    )
    df = df.reset_index(drop=False)
    return df


df = dataloader("dataset_thesis_polish_grid.parquet")
df = df.copy()


# # ===============================================================================================
# 2. Create columns: seasons and seasonal_year
# ===============================================================================================
# NOTE: The columns seasons and seasonal_year are NOT part of the model. These will be used for creating the blocks for split.


def createSeasosn(
    df,
    col_month,
    col_year,
    col_season,
    col_season_year,
):

    seasons = {
        1: "winter",
        2: "winter",
        3: "spring",
        4: "spring",
        5: "spring",
        6: "summer",
        7: "summer",
        8: "summer",
        9: "autumn",
        10: "autumn",
        11: "autumn",
        12: "winter",
    }

    df[col_season] = df[col_month].map(
        seasons
    )  # map de seasons to one and other and save it to columns 'seasons'

    df[col_season_year] = np.where(
        df[col_month]
        == 12,  # place the 12 month of each year to the upcomming year. Eg., december 2015 is part of the winters seasonal_year of 2016.
        df[col_year] + 1,
        df[col_year],
    )

    return df


df = createSeasosn(
    df,
    "month_num",
    "year",
    "seasons",
    "seasonal_year",
)

# ===============================================================================================
# 3. Impute missing value
# ===============================================================================================
# NOTE: Only one missing value present: [2018-10-08 21:00:00+00:00]
# HOW: The missing value is imputed with [linear interpolation]. The imputation of the missing value is done with inear interpolation, as there is only one missing value.
# Linear interpolation, takes the average actual_load at t-1 and t+1.
# NOTE: Effect on label: No, the hour that is imputed was NOT peak hour, or second peak hour.


def imputeValue(df, col_utc, col_load, prior_hour, next_hour, missing_hour):

    # Subsetting the the hours before '2018-10-08 21:00:00+00:00' == t-1 and t+1
    subset = df[(df[col_utc] == prior_hour) | (df[col_utc] == next_hour)]

    # Linear interpolation calculation. Result: 18305.94
    interpolated_value = subset[col_load].sum() / (
        len(subset)
    )  # sums the two value of t-1 and t+1, divided by the number of rows within the DataFrame.

    # Imputate the missing value to actual_load by using utc_datetime
    df.loc[df[col_utc] == missing_hour, col_load] = interpolated_value

    return df


df = imputeValue(
    df,
    "utc_datetime",
    "actual_load",
    "2018-10-08 20:00:00+00:00",
    "2018-10-08 22:00:00+00:00",
    "2018-10-08 21:00:00+00:00",
)

# print(
#     df[df["utc_datetime"] == "2018-10-08 21:00:00+00:00"]
# )  # it worked: actual_load = 18305.94!

# ===============================================================================================
# 4. Drop the days where summertime shifts: days with 23 hours or 25 hours.
# ===============================================================================================
# NOTE: 1. the cest change between 1 and 3 hours at midnight is handled as followed: interpolation between the hour before and hour after. The imputed hour (over 8 years) was in no year peak hour. Therefore, this safe.
# NOTE: 2. The 25th hour during winter time switch (CET) the second hour is dropped.


def correctCalendar(df, col_date, col_datetime, col_hour):

    # creates a DataFrame that counts the number of observations (=hours)
    counter = df.groupby(["local_date"])["hour"].count().reset_index(name="hour_count")

    # subset cest (summer time) = =23, cet (winter time) == 25. These tables will merged with the original df, including new column 'hour_count"
    subset_cest = counter[counter["hour_count"] == 23]
    subset_cet = counter[counter["hour_count"] == 25]

    # copy df and new name
    df_temp = df.copy()

    # merge the two subsets to filter match only equal local_dates. This provides two tables with all columns and the new column per subset.
    df_temp_cest = df_temp.merge(subset_cest, on="local_date", how="inner")
    df_temp_cet = df_temp.merge(subset_cet, on="local_date", how="inner")

    # Filter on the respective logic. For cest this 01:00 and 3:00, whilst for cet this is the two 02:00 hours.
    df_temp_cest = df_temp_cest[
        (df_temp_cest["hour"] == 1) | (df_temp_cest["hour"] == 3)
    ]
    df_temp_cet = df_temp_cet[df_temp_cet["hour"] == 2]

    # groupby on local_date, and take the mean of forecasted_load en actual_load.
    subset_cest = (
        df_temp_cest.groupby(["local_date"])[
            ["forecasted_load", "actual_load", "temperature_c", "dewpoint_c"]
        ]
        .mean()
        .reset_index()
    )
    subset_cet = (
        df_temp_cet.groupby(["local_date"])[
            ["forecasted_load", "actual_load", "temperature_c", "dewpoint_c"]
        ]
        .mean()
        .reset_index()
    )

    # drop de hours that contain 2 times hours
    cet_dates = subset_cet["local_date"]
    rows_drop = df_temp[
        (df_temp["local_date"].isin(cet_dates)) & (df_temp["hour"] == 2)
    ].index
    df_temp = df_temp.drop(index=rows_drop)

    # mean for measured values, first for all calendar and time columns (small trick)
    agg_rules = {
        "utc_datetime": "first",
        "local_datetime": "first",
        "hour": "first",
        "day_name": "first",
        "day_of_week": "first",
        "week": "first",
        "month_num": "first",
        "day_month": "first",
        "year": "first",
        "seasons": "first",
        "seasonal_year": "first",
        "forecasted_load": "mean",
        "actual_load": "mean",
        "temperature_c": "mean",
        "dewpoint_c": "mean",
    }
    # group de measured values
    subset_cest = df_temp_cest.groupby(["local_date"]).agg(agg_rules).reset_index()
    subset_cet = df_temp_cet.groupby(["local_date"]).agg(agg_rules).reset_index()

    # add for both subsets the hour that is 2 o'clock. This is done manually as cst has only 01h and 03h.
    subset_cest["hour"] = 2
    subset_cet["hour"] = 2

    df = pd.concat([df_temp, subset_cest, subset_cet])

    return (
        df.drop(columns=["index"])
        .sort_values(by=["local_date", "hour"])
        .reset_index(drop=True)  # create new index.
    )


df_final = correctCalendar(df, "local_date", "local_datetime", "hour")

# ===============================================================================================
# 4. Save preprocessed dataset as "dataset_thesis_polish_grid_preprocess_01.parquet"
# ===============================================================================================


def saveDataset(df, filename):
    df.to_parquet(filename, index=False)


saveDataset(
    df_final,
    model_path / "dataset_thesis_polish_grid_preprocess_01.parquet",
)

# check
# print(df_final.columns)
