import os
import numpy as np
import pandas as pd


# ===============================================================================================
# 1. readPlan and readSettings: the development winner of one refit
# ===============================================================================================


def readPlan(folder, file_plan, model):

    df_plan = pd.read_csv(folder + file_plan)
    df_plan = df_plan.loc[
        (df_plan["model"] == model) & (df_plan["class_weights"] == "no_weights")
    ].copy()
    if len(df_plan) != 25 or df_plan.duplicated(["role", "variant", "seed"]).any():
        raise ValueError(f"Expected 25 unique refits for {model}")
    return df_plan


def readSettings(df_plan, role, variant, seed):

    selected = df_plan.loc[
        (df_plan["role"] == role)
        & (df_plan["variant"] == variant)
        & (df_plan["seed"] == seed)
    ]
    if len(selected) != 1:
        raise ValueError(f"Expected one plan row for {role}, {variant}, seed {seed}")
    return selected.iloc[0].dropna().to_dict()


# ===============================================================================================
# 2. splitWindows: refit training and test days for IT and TST
# ===============================================================================================


def splitWindows(data, df_refit, window_key, role):

    dates = pd.to_datetime(data["dates"]).to_numpy()
    split_dates = pd.to_datetime(df_refit["local_date"]).to_numpy()
    np.testing.assert_array_equal(dates, split_dates)

    windows = data[window_key]
    labels = data["labels"]
    split = {"channels": data["channels"], "window_key": window_key}

    for part in ["train", "test"]:
        mask = df_refit[role].to_numpy() == part
        split["X_" + part] = windows[mask].astype(np.float32)
        split["y_" + part] = labels[mask].astype(np.int64)
        split["dates_" + part] = dates[mask]
        split["seasons_" + part] = df_refit.loc[mask, "seasons"].to_numpy()

    return split


# ===============================================================================================
# 3. saveResults: Recall@1, supplementary Recall@2 and the 24 hourly test scores
# ===============================================================================================


def predictedHours(scores, labels, rank=1):

    if scores.shape != (len(labels), 24) or not np.isfinite(scores).all():
        raise ValueError("Expected 24 finite hourly scores per day")
    # Stable ascending order puts the later hour last when scores tie.
    ranked = np.argsort(scores, axis=1, kind="stable")
    return ranked[:, -rank]


def saveResults(split, settings, train_scores, test_scores, possible_hours,
                fit_seconds, score_seconds, folder):

    y_train = split["y_train"]
    y_test = split["y_test"]
    train_hour = predictedHours(train_scores, y_train)
    test_hour = predictedHours(test_scores, y_test)
    train_second_hour = predictedHours(train_scores, y_train, rank=2)
    test_second_hour = predictedHours(test_scores, y_test, rank=2)

    df_days = pd.DataFrame({
        "local_date": split["dates_test"],
        "seasons": split["seasons_test"],
        "peak_hour": y_test,
        "predicted_hour": test_hour,
        "second_predicted_hour": test_second_hour,
        "recall_at_1": (test_hour == y_test).astype(int),
        "recall_at_2": ((test_hour == y_test) | (test_second_hour == y_test)).astype(int),
        "peak_hour_in_output": np.isin(y_test, possible_hours),
    })

    df_scores = pd.DataFrame({
        "local_date": np.repeat(split["dates_test"], 24),
        "hour": np.tile(np.arange(24), len(y_test)),
        "score": test_scores.reshape(-1),
        "peak_hour": np.repeat(y_test, 24),
    })
    df_scores["is_peak"] = df_scores["hour"] == df_scores["peak_hour"]

    for key in ["model", "role", "variant", "seed", "class_weights"]:
        df_scores[key] = settings[key]
        df_days[key] = settings[key]

    df_scores.to_csv(folder + "test_scores.csv", index=False)
    df_days.to_csv(folder + "test_days.csv", index=False)

    summary = dict(settings)
    summary["n_train_days_refit"] = len(y_train)
    summary["n_test_days"] = len(y_test)
    summary["train_recall_at_1"] = (train_hour == y_train).mean()
    summary["test_recall_at_1"] = df_days["recall_at_1"].mean()
    summary["train_recall_at_2"] = ((train_hour == y_train) | (train_second_hour == y_train)).mean()
    summary["test_recall_at_2"] = df_days["recall_at_2"].mean()
    summary["test_output_coverage"] = df_days["peak_hour_in_output"].mean()
    summary["fit_seconds"] = fit_seconds
    summary["score_seconds"] = score_seconds
    pd.DataFrame([summary]).to_csv(folder + "summary.csv", index=False)


def resultFolder(folder_results, role, variant, seed):

    folder = folder_results + f"{role}_{variant}_seed{seed}_no_weights/"
    os.makedirs(folder, exist_ok=False)
    return folder


# ===============================================================================================
# 4. Named rounds: role, scaling and prepared window key for the neural models
# ===============================================================================================

# NOTE: the refit only uses instance normalisation, the scaling chosen on validation.
rounds = [
    ("role_id", "instance_normalisation", "windows_instance_normalisation"),
    ("role_cs_winter", "instance_normalisation", "windows_instance_normalisation"),
    ("role_cs_spring", "instance_normalisation", "windows_instance_normalisation"),
    ("role_cs_summer", "instance_normalisation", "windows_instance_normalisation"),
    ("role_cs_autumn", "instance_normalisation", "windows_instance_normalisation"),
]
