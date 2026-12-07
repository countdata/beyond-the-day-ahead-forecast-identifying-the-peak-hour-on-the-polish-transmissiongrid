import pandas as pd
import numpy as np
from datetime import date
from pathlib import Path

# ===============================================================================================
# 1. Read dataset
# ===============================================================================================

project_path = Path(__file__).resolve().parents[1]
model_path = project_path / "data" / "models"
buffer_days = 26


def dataloader(filename):
    df = pd.read_parquet(model_path / filename)
    df = df.reset_index(drop=True)
    return df


df = dataloader("dataset_thesis_polish_grid_preprocess_02.parquet")
df = df.copy()


# ===============================================================================================
# Day-level table - df_day: one row per day with local_date, seasonal_year and seasons
# ===============================================================================================
# NOTE: the day-level table helps couting and selecting days simple.


def daylevelBuilder(df, col_date, col_season, col_year, col_day):

    df_days = (
        df.groupby([col_date, col_season, col_year])[col_day].unique().reset_index()
    )
    df_days = df_days.drop(columns=["day_of_week"])

    return df_days


df_day = daylevelBuilder(df, "local_date", "seasons", "seasonal_year", "day_of_week")
df_day = df_day.copy()

# ===============================================================================================
# thinIdPool: the ID pool leaves out every fourth day per season
# ===============================================================================================


def thinIdPool(df_day, col_date, col_season, col_year):

    # subset the training days to 2016-2021 (without 2022)
    years = np.arange(2016, 2022, 1).tolist()
    seasons = ["winter", "spring", "summer", "autumn"]
    subset = df_day[df_day[col_year].isin(years)]

    subsets_2016_2021 = {}
    for sidx, season in enumerate(seasons):
        subsets_2016_2021[f"{season}"] = (
            subset.loc[(subset[col_season] == season)]
            .sort_values(col_date)
            .reset_index(drop=True)
        )
        subsets_2016_2021[f"{season}"] = subsets_2016_2021[f"{season}"][
            subsets_2016_2021[f"{season}"].index % 4 != 3
        ]

    subsets_2016_2021 = pd.concat(
        subsets_2016_2021.values(), ignore_index=True
    ).sort_values(col_date)

    # subset for refit on train and val to 2016-2022 (with 2022)
    years = np.arange(2016, 2023, 1).tolist()
    subset = df_day[df_day[col_year].isin(years)]

    subsets_2016_2022 = {}
    for sidx, season in enumerate(seasons):
        subsets_2016_2022[f"{season}"] = (
            subset.loc[(subset[col_season] == season)]
            .sort_values(col_date)
            .reset_index(drop=True)
        )
        subsets_2016_2022[f"{season}"] = subsets_2016_2022[f"{season}"][
            subsets_2016_2022[f"{season}"].index % 4 != 3
        ]

    subsets_2016_2022 = pd.concat(
        subsets_2016_2022.values(), ignore_index=True
    ).sort_values(col_date)

    return subsets_2016_2021, subsets_2016_2022


pool_tune, pool_refit = thinIdPool(df_day, "local_date", "seasons", "seasonal_year")
# print(df_id, df_refit)


# ===============================================================================================
# buildTuningSplit: train 2016-2021, validation 2022, test 2023
# ===============================================================================================


def buildTuningSplit(
    df_day, df_id, col_date, col_season, col_season_year, val_year, test_year
):
    # subset df_id and make copy of df_day and save as df
    df_id = df_id[[col_date, col_season, col_season_year]]
    df = df_day.copy()

    # subset the df based on split
    df_train = df_day.copy()
    years = np.arange(2016, 2022, 1).tolist()
    df_train = df_train[df_train[col_season_year].isin(years)]
    df_train["split"] = "train"

    df_val = df.copy()
    years = [val_year]
    df_val = df_val[df_val[col_season_year].isin(years)]
    df_val["split"] = "val"

    df_test = df.copy()
    years = [test_year]
    df_test = df_test[df_test[col_season_year].isin(years)]
    df_test["split"] = "test"

    # part 2: assign cols with dedicated role for in distribution models.

    # 5 options for role id: train, val, test, np.nan (np.nan = left out days)

    # Assing train to range between 2016 and 2021
    df_train.loc[(df_train[col_date].isin(df_id[col_date]), "role_id")] = "train"

    # The first 7 days has nan by defition, because of de lag features.
    df_train.loc[
        (
            df_train[col_date].between(
                date(2015, 12, 1), date(2015, 12, 7), inclusive="both"
            ),
            "role_id",
        )
    ] = np.nan

    # if outside training range than nan.
    df_train.loc[(~df_train[col_date].isin(df_id[col_date]), "role_id")] = (
        np.nan
    )  # for the in distribution every 4th row is deleted. Therefore, missing. This is imputed with np.nan.

    # role_id for the year 2022 is validation thus 'val'
    df_val.loc[(~df_val[col_date].isin(df_id[col_date]), "role_id")] = "val"

    # role_id for the year 2023 is test thus 'test'
    df_test.loc[(~df_test[col_date].isin(df_id[col_date]), "role_id")] = "test"

    # concat the train, val and test set.
    df_full = pd.concat([df_train, df_val, df_test])

    # part 3: assign cols with dedicated role for cross seasons models. If we train on season X, than season X is left out in test.
    seasons = ["winter", "spring", "summer", "autumn"]
    for season in seasons:

        df_full[f"role_cs_{season}"] = df_full["split"]

        df_full[f"role_cs_{season}"] = pd.Series(
            np.nan, index=df_full.index, dtype=object
        )  # the held out season gets nan in train, 'val' in 2022 and 'test' in 2023.

        # assign role to ...
        df_full.loc[
            (df_full[col_season] != season) & (df_full["split"] == "train"),
            f"role_cs_{season}",
        ] = "train"

        # validation is the held-out season of 2022, the same season as the test in 2023.
        df_full.loc[
            (df_full[col_season] == season) & (df_full["split"] == "val"),
            f"role_cs_{season}",
        ] = "val"

        df_full.loc[
            (df_full[col_season] == season) & (df_full["split"] == "test"),
            f"role_cs_{season}",
        ] = "test"

        df_full.loc[
            df_full[col_date].between(
                date(2015, 12, 1), date(2015, 12, 7), inclusive="both"
            ),
            f"role_cs_{season}",
        ] = np.nan

    return df_full


split_tune = buildTuningSplit(
    df_day, pool_tune, "local_date", "seasons", "seasonal_year", 2022, 2023
)

# # ===============================================================================================
# # BuildRefitSplit: the same function as buildTuningSplit but the validation year becomes trianing
# # ===============================================================================================


def buildRefitSplit(df_day, df_refit, col_date, col_season, col_season_year, test_year):

    # subset df_refit and make copy of df_day and save as df
    df_refit = df_refit[[col_date, col_season, col_season_year]]
    df = df_day.copy()

    # subset the df based on split.
    df_train = df_day.copy()
    years = np.arange(2016, test_year, 1).tolist()
    df_train = df_train[df_train[col_season_year].isin(years)]
    df_train["split"] = "train"

    df_test = df.copy()
    years = [test_year]
    df_test = df_test[df_test[col_season_year].isin(years)]
    df_test["split"] = "test"

    # part 2: assign cols with dedicated role for in distribution models.

    # Split train has 2 options train or nan, where nan is decided by 2 things.
    df_train.loc[(df_train[col_date].isin(df_refit[col_date]), "role_id")] = (
        "train"  # train if between 2016 and 2022
    )
    df_train.loc[(~df_train[col_date].isin(df_refit[col_date]), "role_id")] = (
        np.nan
    )  # nan if it falls outside the range of train

    df_train.loc[
        (
            df_train[col_date].between(
                date(2015, 12, 1), date(2015, 12, 7), inclusive="both"
            ),
            "role_id",
        )
    ] = np.nan  # The first 7 days has nan by defition, because of de lag features.

    df_test.loc[(~df_test[col_date].isin(df_refit[col_date]), "role_id")] = "test"

    # concat the train and test set
    df_full = pd.concat([df_train, df_test])

    # part 3: assign cols with dedicated role for cross seasons models. If we train on season X, than season X is left out in test.
    seasons = ["winter", "spring", "summer", "autumn"]
    for season in seasons:
        df_full[f"role_cs_{season}"] = df_full["split"]

        df_full[f"role_cs_{season}"] = pd.Series(
            np.nan,
            index=df_full.index,
            dtype=object,  # dtype to object for nan otherwise two types of dtypes in one series. pandas does not like.
        )  # the held out seasons in train and val gets nan, and in the test year it gets 'test'.

        df_full.loc[
            (df_full[col_season] != season) & (df_full["split"] == "train"),
            f"role_cs_{season}",
        ] = "train"
        df_full.loc[
            (df_full[col_season] == season) & (df_full["split"] == "test"),
            f"role_cs_{season}",
        ] = "test"

        df_full.loc[
            df_full[col_date].between(
                date(2015, 12, 1), date(2015, 12, 7), inclusive="both"
            ),
            f"role_cs_{season}",
        ] = np.nan

    return df_full


split_refit = buildRefitSplit(
    df_day, pool_refit, "local_date", "seasons", "seasonal_year", 2023
)


# ===============================================================================================
# applyBuffer: remove training days that lie within 26 days of validation or test
# ===============================================================================================


def applyBuffer(df, col_date, role_cols, buffer_days):
    df = df.copy()

    for col in role_cols:
        # 1. the first day of each season in validated or tested
        first_day = df.loc[df[col].isin(["val", "test"]), col_date].min()

        # 2. the buffer starts the selected number of days before that day
        buffer_start = first_day - pd.Timedelta(days=buffer_days)

        # 3. the training days inside the buffer
        in_buffer = (df[col_date] >= buffer_start) & (df[col_date] < first_day)
        is_train = df[col] == "train"

        # 4. these days are no training target anymore
        df.loc[in_buffer & is_train, col] = np.nan

    return df


# each round the buffer needs to apply to a different season
role_cols = [
    "role_id",
    "role_cs_winter",
    "role_cs_spring",
    "role_cs_summer",
    "role_cs_autumn",
]

split_tune = applyBuffer(split_tune, "local_date", role_cols, buffer_days)
split_refit = applyBuffer(split_refit, "local_date", role_cols, buffer_days)
# print(split_tune, split_refit)


# ===============================================================================================
# Save the split dataframes as parquet.
# ===============================================================================================


def saveSplits(df1, df2, filename1, filename2):
    df1.to_parquet(filename1, index=False)
    df2.to_parquet(filename2, index=False)


saveSplits(
    split_tune,
    split_refit,
    model_path / "dataset_thesis_polish_grid_split_tune_five_seeds.parquet",
    model_path / "dataset_thesis_polish_grid_split_refit_five_seeds.parquet",
)
