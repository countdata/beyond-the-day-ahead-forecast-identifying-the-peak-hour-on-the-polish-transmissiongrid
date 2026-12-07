import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import top_k_accuracy_score
from sklearn.model_selection import ParameterSampler
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from permutation_importance import savePermutationScores

# ===============================================================================================
# 1. readModelData: the hourly Random Forest table and the split roles saved by preprocess_05_scaling
# ===============================================================================================


def readModelData(folder, file_rf, file_tune, file_refit):

    df_rf = pd.read_parquet(folder + file_rf).reset_index(drop=True)
    df_tune = pd.read_parquet(folder + file_tune).reset_index(drop=True)
    df_refit = pd.read_parquet(folder + file_refit).reset_index(drop=True)

    return df_rf, df_tune, df_refit


# NOTE: the project folder is read from the place of this script (models),
#       so the same script runs on every pc.
folder_project = Path(__file__).resolve().parents[1].as_posix() + "/"

df_rf, df_tune, df_refit = readModelData(
    folder_project + "data/models/",
    "random_forest_data.parquet",
    "dataset_thesis_polish_grid_split_tune_five_seeds.parquet",
    "dataset_thesis_polish_grid_split_refit_five_seeds.parquet",
)


# ===============================================================================================
# 2. splitRound: select the training and validation hours of one round
# ===============================================================================================
# The split table has one row per day. The RF table has 24 rows per day.
# Keep the rows in date and hour order so that each group of 24 belongs to one day.


def splitRound(df_rf, df_tune, col_role):

    dates_train = df_tune.loc[df_tune[col_role] == "train", "local_date"]
    dates_val = df_tune.loc[df_tune[col_role] == "val", "local_date"]

    train = df_rf.loc[df_rf["local_date"].isin(dates_train)].sort_values(
        ["local_date", "hour"]
    )
    val = df_rf.loc[df_rf["local_date"].isin(dates_val)].sort_values(
        ["local_date", "hour"]
    )

    # rank_actual == 1 is the observed peak hour. Actual load and its rank are outcomes.
    # The 106 RF features, the same list and order as in refit_random_forest.py. The table
    # also holds dates, the day name and the outcomes, those are no inputs.
    features = ["forecasted_load", "temperature_c", "is_weekend", "humidity"]
    for lag in range(1, 25):
        features.extend([f"temp_m_{lag}", f"load_m_{lag}"])
    for lead in range(1, 24):
        features.extend([f"temp_p_{lead}", f"load_p_{lead}"])
    for lag in range(2, 8):
        features.append(f"actual_load_{lag}")
    features.extend(["rank_load_prevDay", "rank_load_forecast"])

    X_train = train[features]
    X_val = val[features]

    return {
        "X_train": X_train,
        "y_train": (train["rank_actual"] == 1).to_numpy(dtype=int),
        "dates_train": train["local_date"].to_numpy()[::24],
        "X_val": X_val,
        "y_val": (val["rank_actual"] == 1).to_numpy(dtype=int),
        "dates_val": val["local_date"].to_numpy()[::24],
    }


split_id = splitRound(df_rf, df_tune, "role_id")
split_cs_winter = splitRound(df_rf, df_tune, "role_cs_winter")
split_cs_spring = splitRound(df_rf, df_tune, "role_cs_spring")
split_cs_summer = splitRound(df_rf, df_tune, "role_cs_summer")
split_cs_autumn = splitRound(df_rf, df_tune, "role_cs_autumn")


# ===============================================================================================
# 3. scaleRound: the four scaling variants of one round
# ===============================================================================================
# Standardised and minmax fit on training hours only.
# Instance normalisation uses the 24 hours of each day separately.


def perDayNormalisation(X, cols_scale):

    result = X.copy()
    values = X[cols_scale].to_numpy(dtype=float).reshape(-1, 24, len(cols_scale))
    mean = values.mean(axis=1, keepdims=True)
    std = values.std(axis=1, keepdims=True)
    std[std == 0] = 1
    result[cols_scale] = ((values - mean) / std).reshape(-1, len(cols_scale))

    return result


def scaleRound(split, variant, cols_not_scaled):

    scaled = dict(split)
    scaled["scaler"] = None
    cols_scale = [col for col in split["X_train"].columns if col not in cols_not_scaled]

    if variant in ["standardised", "minmax"]:
        scaler = StandardScaler() if variant == "standardised" else MinMaxScaler()
        scaler.fit(split["X_train"][cols_scale])

        for part in ["X_train", "X_val"]:
            scaled[part] = split[part].copy()
            scaled[part][cols_scale] = scaler.transform(split[part][cols_scale])

        scaled["scaler"] = scaler

    if variant == "instance_normalisation":
        scaled["X_train"] = perDayNormalisation(split["X_train"], cols_scale)
        scaled["X_val"] = perDayNormalisation(split["X_val"], cols_scale)

    return scaled


cols_not_scaled = ["is_weekend", "rank_load_forecast", "rank_load_prevDay"]

split_id_standardised = scaleRound(split_id, "standardised", cols_not_scaled)
split_cs_winter_standardised = scaleRound(
    split_cs_winter, "standardised", cols_not_scaled
)
split_cs_spring_standardised = scaleRound(
    split_cs_spring, "standardised", cols_not_scaled
)
split_cs_summer_standardised = scaleRound(
    split_cs_summer, "standardised", cols_not_scaled
)
split_cs_autumn_standardised = scaleRound(
    split_cs_autumn, "standardised", cols_not_scaled
)

split_id_instance = scaleRound(split_id, "instance_normalisation", cols_not_scaled)
split_cs_winter_instance = scaleRound(
    split_cs_winter, "instance_normalisation", cols_not_scaled
)
split_cs_spring_instance = scaleRound(
    split_cs_spring, "instance_normalisation", cols_not_scaled
)
split_cs_summer_instance = scaleRound(
    split_cs_summer, "instance_normalisation", cols_not_scaled
)
split_cs_autumn_instance = scaleRound(
    split_cs_autumn, "instance_normalisation", cols_not_scaled
)

split_id_minmax = scaleRound(split_id, "minmax", cols_not_scaled)
split_cs_winter_minmax = scaleRound(split_cs_winter, "minmax", cols_not_scaled)
split_cs_spring_minmax = scaleRound(split_cs_spring, "minmax", cols_not_scaled)
split_cs_summer_minmax = scaleRound(split_cs_summer, "minmax", cols_not_scaled)
split_cs_autumn_minmax = scaleRound(split_cs_autumn, "minmax", cols_not_scaled)

split_id_raw = scaleRound(split_id, "raw", cols_not_scaled)
split_cs_winter_raw = scaleRound(split_cs_winter, "raw", cols_not_scaled)
split_cs_spring_raw = scaleRound(split_cs_spring, "raw", cols_not_scaled)
split_cs_summer_raw = scaleRound(split_cs_summer, "raw", cols_not_scaled)
split_cs_autumn_raw = scaleRound(split_cs_autumn, "raw", cols_not_scaled)


# ===============================================================================================
# 4. Parameter grid Random Forest
# ===============================================================================================

param_distributions_random_forest = {
    "n_estimators": [50, 100, 200, 500, 1000, 2000],
    "max_depth": [5, 10, 20, 40, 60],
}

# Draw the candidates once. Every round, scaler and seed uses this same list.
search_seed = 42

candidates_random_forest = list(
    ParameterSampler(
        param_distributions_random_forest,
        n_iter=5,
        random_state=search_seed,
    )
)


# ===============================================================================================
# 5. predictScores: the probability of a peak for each of the 24 hours
# ===============================================================================================


def predictScores(model, X, y, dates):

    scores = model.predict_proba(X)[:, 1].reshape(-1, 24)
    peak_hours = y.reshape(-1, 24).argmax(axis=1)

    df_scores = pd.DataFrame(
        {
            "local_date": np.repeat(dates, 24),
            "hour": np.tile(np.arange(24), len(dates)),
            "score": scores.reshape(-1),
            "peak_hour": np.repeat(peak_hours, 24),
        }
    )
    df_scores["is_peak"] = df_scores["hour"] == df_scores["peak_hour"]

    return scores, peak_hours, df_scores


# ===============================================================================================
# 6. randomSearchTuning: compare five candidates on the same validation days
# ===============================================================================================
# NOTE: called in block 8, once per seed.


def randomSearchTuning(split, model, candidates, settings, folder):

    rows = []

    for candidate, params in enumerate(candidates):
        forest = clone(model).set_params(**params)
        forest.fit(split["X_train"], split["y_train"])

        train_scores, train_hours, df_train = predictScores(
            forest, split["X_train"], split["y_train"], split["dates_train"]
        )
        val_scores, val_hours, df_val = predictScores(
            forest, split["X_val"], split["y_val"], split["dates_val"]
        )

        row = dict(settings)
        row["candidate"] = candidate
        row["param_n_estimators"] = params["n_estimators"]
        row["param_max_depth"] = params["max_depth"]

        for k in [1, 2]:
            row[f"train_recall_at_{k}"] = top_k_accuracy_score(
                train_hours, train_scores, k=k, labels=np.arange(24)
            )
            row[f"val_recall_at_{k}"] = top_k_accuracy_score(
                val_hours, val_scores, k=k, labels=np.arange(24)
            )

        row["gap_recall_at_1"] = row["train_recall_at_1"] - row["val_recall_at_1"]
        rows.append(row)

    # NOTE: no forest is saved here. The winner is only known after all five seeds (block 7b).
    df_search = pd.DataFrame(rows)
    df_search.to_csv(folder + "search.csv", index=False)

    return df_search


# ===============================================================================================
# 7. validationImportance: shuffle whole feature profiles between validation days
# ===============================================================================================


def validationImportance(split, folder, settings):

    saved = joblib.load(folder + "model_tune.joblib")
    forest = saved["model"]
    features = saved["features"]
    windows = (
        split["X_val"].to_numpy().reshape(-1, 24, len(features)).transpose(0, 2, 1)
    )
    labels = split["y_val"].reshape(-1, 24).argmax(axis=1)

    def predictPermutation(windows):
        values = windows.transpose(0, 2, 1).reshape(-1, len(features))
        frame = pd.DataFrame(values, columns=features)
        return forest.predict_proba(frame)[:, 1].reshape(-1, 24)

    savePermutationScores(
        predictPermutation,
        windows,
        labels,
        split["dates_val"],
        features,
        folder,
        settings,
        n_repeats=10,
    )


# ===============================================================================================
# 7b. selectWinner: one candidate per round, chosen on the mean of the five seeds
# ===============================================================================================
# NOTE: every seed trains the same candidates, so the winner is only known after the last seed.
#       All five seeds continue with this one candidate.
# NOTE: a forest with the same seed and settings is the same forest as in the search. So the
#       winner is fitted again here, instead of saving all five candidates of every seed.
# NOTE: called in block 8, once per round after the last seed.


def selectWinner(split, candidates, runs):

    # Part 1 - the search tables of the five seeds below each other
    # runs --> one (settings, folder, model, df_search) per seed
    searches = []
    for settings, folder, model, df_search in runs:
        searches.append(df_search)
    df_all = pd.concat(searches, ignore_index=True)

    # Part 2 - the winner: the highest mean validation recall@1 over the seeds
    # Rounded, so equal means stay equal.
    mean_recall = df_all.groupby("candidate")["val_recall_at_1"].mean().round(10)

    # A tie keeps the first candidate.
    best_candidate = int(mean_recall.idxmax())
    best_params = candidates[best_candidate]

    results = []

    # Part 3 - per seed: mark the winner, fit and save it and run the permutations
    for settings, folder, model, df_search in runs:
        df_search["mean_val_recall_at_1"] = df_search["candidate"].map(mean_recall)
        df_search["selected"] = df_search["candidate"] == best_candidate
        df_search.to_csv(folder + "search.csv", index=False)

        forest = clone(model).set_params(**best_params)
        forest.fit(split["X_train"], split["y_train"])

        train_scores, train_hours, df_train = predictScores(
            forest, split["X_train"], split["y_train"], split["dates_train"]
        )
        val_scores, val_hours, df_val = predictScores(
            forest, split["X_val"], split["y_val"], split["dates_val"]
        )

        # The fitted winner must give the validation score of the search.
        df_best = df_search.loc[df_search["selected"]].copy()
        val_recall = top_k_accuracy_score(
            val_hours, val_scores, k=1, labels=np.arange(24)
        )
        if val_recall != df_best["val_recall_at_1"].item():
            raise ValueError("The saved forest differs from the forest of the search")

        joblib.dump(
            {
                "model": forest,
                "features": list(split["X_train"].columns),
                "scaler": split["scaler"],
                "best_params": best_params,
                "settings": settings,
            },
            folder + "model_tune.joblib",
            compress=3,
        )

        for key, value in settings.items():
            df_train[key] = value
            df_val[key] = value

        df_train.to_csv(folder + "train_scores.csv", index=False)
        df_val.to_csv(folder + "validation_scores.csv", index=False)

        validationImportance(split, folder, settings)

        df_best["permutation_repeats"] = 10
        df_best.to_csv(folder + "summary.csv", index=False)
        results.append(df_best)

    return pd.concat(results, ignore_index=True)


# ===============================================================================================
# 8. runRounds: use the prepared splits for every seed and class-weight option
# ===============================================================================================


def runRounds(rounds, candidates, seeds, class_weights, folder_results):

    results = []

    for role, variant, split in rounds:
        for weight_name, weight in class_weights.items():

            # Every seed trains exactly the same candidates in the same order.
            runs = []

            for seed in seeds:
                folder = folder_results + f"{role}_{variant}_seed{seed}_{weight_name}/"
                os.makedirs(folder)

                model = RandomForestClassifier(
                    random_state=seed, class_weight=weight, n_jobs=-1
                )
                settings = {
                    "model": "random_forest",
                    "role": role,
                    "variant": variant,
                    "seed": seed,
                    "class_weights": weight_name,
                    "buffer_days": 26,
                    "selection_metric": "mean_recall_at_1",
                    "search_seed": search_seed,
                    "n_iter": len(candidates),
                }

                df_search = randomSearchTuning(
                    split, model, candidates, settings, folder
                )
                runs.append((settings, folder, model, df_search))

            best = selectWinner(split, candidates, runs)
            results.append(best)

    return pd.concat(results, ignore_index=True)


rounds = [
    ("role_id", "raw", split_id_raw),
    ("role_cs_winter", "raw", split_cs_winter_raw),
    ("role_cs_spring", "raw", split_cs_spring_raw),
    ("role_cs_summer", "raw", split_cs_summer_raw),
    ("role_cs_autumn", "raw", split_cs_autumn_raw),
    ("role_id", "instance_normalisation", split_id_instance),
    ("role_cs_winter", "instance_normalisation", split_cs_winter_instance),
    ("role_cs_spring", "instance_normalisation", split_cs_spring_instance),
    ("role_cs_summer", "instance_normalisation", split_cs_summer_instance),
    ("role_cs_autumn", "instance_normalisation", split_cs_autumn_instance),
    ("role_id", "standardised", split_id_standardised),
    ("role_cs_winter", "standardised", split_cs_winter_standardised),
    ("role_cs_spring", "standardised", split_cs_spring_standardised),
    ("role_cs_summer", "standardised", split_cs_summer_standardised),
    ("role_cs_autumn", "standardised", split_cs_autumn_standardised),
    ("role_id", "minmax", split_id_minmax),
    ("role_cs_winter", "minmax", split_cs_winter_minmax),
    ("role_cs_spring", "minmax", split_cs_spring_minmax),
    ("role_cs_summer", "minmax", split_cs_summer_minmax),
    ("role_cs_autumn", "minmax", split_cs_autumn_minmax),
]

# NOTE: for a short trial run use rounds[:1], two seeds and candidates_random_forest[:2].
#       Give the trial its own results folder, because the full run stops when a folder
#       already exists.
results_rf = runRounds(
    rounds,
    candidates_random_forest,
    [42, 555, 666, 777, 888],
    {"no_weights": None, "balanced": "balanced"},
    folder_project + "results/RF_tune_five_seeds/",
)
