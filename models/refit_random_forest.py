from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from permutation_importance import saveTestPermutationScores
from refit_common import readPlan, readSettings, resultFolder, rounds, saveResults


# ===============================================================================================
# 1. readModelData: the 106 RF features in development order
# ===============================================================================================


def readModelData(folder, file_rf, file_refit):

    features = ["forecasted_load", "temperature_c", "is_weekend", "humidity"]
    for lag in range(1, 25):
        features.extend([f"temp_m_{lag}", f"load_m_{lag}"])
    for lead in range(1, 24):
        features.extend([f"temp_p_{lead}", f"load_p_{lead}"])
    for lag in range(2, 8):
        features.append(f"actual_load_{lag}")
    features.extend(["rank_load_prevDay", "rank_load_forecast"])

    columns = ["local_date", "hour", "rank_actual"] + features
    df_rf = pd.read_parquet(folder + file_rf, columns=columns)
    df_refit = pd.read_parquet(folder + file_refit)
    return df_rf, df_refit, features


# ===============================================================================================
# 2. splitRound and scaleRound: the hours and labels for one refit
# ===============================================================================================


def splitRound(df_rf, df_refit, features, role):

    split = {}
    for part in ["train", "test"]:
        days = df_refit.loc[df_refit[role] == part, ["local_date", "seasons"]]
        days = days.sort_values("local_date")
        hours = df_rf.merge(days, on="local_date", validate="many_to_one")
        hours = hours.sort_values(["local_date", "hour"])

        np.testing.assert_array_equal(hours["local_date"], np.repeat(days["local_date"], 24))
        np.testing.assert_array_equal(hours["hour"], np.tile(np.arange(24), len(days)))
        peaks = hours["rank_actual"].eq(1).to_numpy().reshape(-1, 24)
        if not (peaks.sum(axis=1) == 1).all():
            raise ValueError("Expected one observed peak per day")

        split["X_" + part] = hours[features].reset_index(drop=True)
        split["y_" + part] = peaks.argmax(axis=1)
        split["dates_" + part] = days["local_date"].to_numpy()
        split["seasons_" + part] = days["seasons"].to_numpy()
        if part == "train":
            split["y_hourly_train"] = peaks.reshape(-1).astype(int)

    return split


def perDayNormalisation(X, columns):

    values = X[columns].to_numpy(dtype=float).reshape(-1, 24, len(columns))
    mean = np.nanmean(values, axis=1, keepdims=True)
    std = np.nanstd(values, axis=1, keepdims=True)
    std[std == 0] = 1
    X[columns] = ((values - mean) / std).reshape(-1, len(columns))


def scaleRound(split, variant):

    keep = ["is_weekend", "rank_load_forecast", "rank_load_prevDay"]
    columns = [col for col in split["X_train"].columns if col not in keep]
    scaler = None

    if variant in ["standardised", "minmax"]:
        scaler = StandardScaler() if variant == "standardised" else MinMaxScaler()
        scaler.fit(split["X_train"][columns])
        for part in ["X_train", "X_test"]:
            split[part][columns] = scaler.transform(split[part][columns])

    if variant == "instance_normalisation":
        perDayNormalisation(split["X_train"], columns)
        perDayNormalisation(split["X_test"], columns)

    return scaler


# ===============================================================================================
# 3. runRounds: refit one forest for each row of the plan
# ===============================================================================================


def runRounds(df_rf, df_refit, features, df_plan, rounds, seeds, folder_results):

    for role, variant, window_key in rounds:
        split = splitRound(df_rf, df_refit, features, role)
        scaler = scaleRound(split, variant)

        for seed in seeds:
            settings = readSettings(df_plan, role, variant, seed)
            folder = resultFolder(folder_results, role, variant, seed)
            print(folder, flush=True)

            start = perf_counter()
            forest = RandomForestClassifier(
                n_estimators=int(settings["param_n_estimators"]),
                max_depth=int(settings["param_max_depth"]),
                random_state=seed,
                class_weight=None,
                n_jobs=-1,
            )
            forest.fit(split["X_train"], split["y_hourly_train"])
            fit_seconds = perf_counter() - start

            start = perf_counter()
            train_scores = forest.predict_proba(split["X_train"])[:, 1].reshape(-1, 24)
            test_scores = forest.predict_proba(split["X_test"])[:, 1].reshape(-1, 24)
            score_seconds = perf_counter() - start

            joblib.dump({
                "model": forest,
                "features": features,
                "scaler": scaler,
                "settings": settings,
            }, folder + "model_refit.joblib", compress=3)
            saveResults(split, settings, train_scores, test_scores, np.arange(24),
                        fit_seconds, score_seconds, folder)

            # 10 permutations per feature group on the test days of this refit.
            # The RF table has 24 rows per day --> days, features, hours for the permutation.
            windows = (
                split["X_test"].to_numpy().reshape(-1, 24, len(features)).transpose(0, 2, 1)
            )

            def predictPermutation(windows):
                values = windows.transpose(0, 2, 1).reshape(-1, len(features))
                frame = pd.DataFrame(values, columns=features)
                return forest.predict_proba(frame)[:, 1].reshape(-1, 24)

            saveTestPermutationScores(
                predictPermutation,
                windows,
                split["y_test"],
                split["dates_test"],
                features,
                folder,
                settings,
                n_repeats=10,
            )


# NOTE: the project folder is read from the place of this script (models),
#       so the same script runs on every pc.
folder_project = Path(__file__).resolve().parents[1].as_posix() + "/"

df_rf, df_refit, features = readModelData(
    folder_project + "data/models/",
    "random_forest_data.parquet",
    "dataset_thesis_polish_grid_split_refit_five_seeds.parquet",
)

df_plan = readPlan(
    folder_project + "results/",
    "refit_plan_five_seeds.csv",
    "random_forest",
)

runRounds(
    df_rf,
    df_refit,
    features,
    df_plan,
    rounds,
    [42, 555, 666, 777, 888],
    folder_project + "results/RF_refit_five_seeds/",
)
