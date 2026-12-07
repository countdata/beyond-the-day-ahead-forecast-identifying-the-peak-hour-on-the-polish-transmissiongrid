import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from sklearn.metrics import log_loss, top_k_accuracy_score
from sklearn.model_selection import ParameterSampler
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset
from tsai.models.TST import TST

from permutation_importance import savePermutationScores

# ===============================================================================================
# 1. readModelData: the prepared windows, labels and split roles saved by preprocess_05_scaling
# ===============================================================================================


def readModelData(folder, file_windows, file_tune, file_refit):

    with np.load(folder + file_windows) as data:
        arrays = {}
        for name in data.files:
            arrays[name] = data[name]

    df_tune = pd.read_parquet(folder + file_tune).reset_index(drop=True)
    df_refit = pd.read_parquet(folder + file_refit).reset_index(drop=True)

    return arrays, df_tune, df_refit


# NOTE: the project folder is read from the place of this script (models),
#       so the same script runs on every pc.
folder_project = Path(__file__).resolve().parents[1].as_posix() + "/"

model_data, df_tune, df_refit = readModelData(
    folder_project + "data/models/",
    "deeplearning_windows_models_five_seeds.npz",
    "dataset_thesis_polish_grid_split_tune_five_seeds.parquet",
    "dataset_thesis_polish_grid_split_refit_five_seeds.parquet",
)


# ===============================================================================================
# 2. splitRound: select the prepared windows and labels of one tuning round
# ===============================================================================================


def splitRound(model_data, df_tune, window_key, col_role):

    windows = model_data[window_key]
    train = df_tune[col_role].to_numpy() == "train"
    val = df_tune[col_role].to_numpy() == "val"

    return {
        "X_train": windows[train].astype(np.float32),
        "y_train": model_data["labels"][train].astype(np.int64),
        "dates_train": model_data["dates"][train],
        "X_val": windows[val].astype(np.float32),
        "y_val": model_data["labels"][val].astype(np.int64),
        "dates_val": model_data["dates"][val],
    }


# Standardised windows: one set of prepared windows per role.
split_id = splitRound(model_data, df_tune, "windows_scaled_tune_role_id", "role_id")
split_cs_winter = splitRound(
    model_data, df_tune, "windows_scaled_tune_role_cs_winter", "role_cs_winter"
)
split_cs_spring = splitRound(
    model_data, df_tune, "windows_scaled_tune_role_cs_spring", "role_cs_spring"
)
split_cs_summer = splitRound(
    model_data, df_tune, "windows_scaled_tune_role_cs_summer", "role_cs_summer"
)
split_cs_autumn = splitRound(
    model_data, df_tune, "windows_scaled_tune_role_cs_autumn", "role_cs_autumn"
)

# Instance normalisation: each day's features have already been normalised.
split_id_instance = splitRound(
    model_data, df_tune, "windows_instance_normalisation", "role_id"
)
split_cs_winter_instance = splitRound(
    model_data, df_tune, "windows_instance_normalisation", "role_cs_winter"
)
split_cs_spring_instance = splitRound(
    model_data, df_tune, "windows_instance_normalisation", "role_cs_spring"
)
split_cs_summer_instance = splitRound(
    model_data, df_tune, "windows_instance_normalisation", "role_cs_summer"
)
split_cs_autumn_instance = splitRound(
    model_data, df_tune, "windows_instance_normalisation", "role_cs_autumn"
)

# Minmax windows: one set of prepared windows per role.
split_id_minmax = splitRound(
    model_data, df_tune, "windows_minmax_tune_role_id", "role_id"
)
split_cs_winter_minmax = splitRound(
    model_data, df_tune, "windows_minmax_tune_role_cs_winter", "role_cs_winter"
)
split_cs_spring_minmax = splitRound(
    model_data, df_tune, "windows_minmax_tune_role_cs_spring", "role_cs_spring"
)
split_cs_summer_minmax = splitRound(
    model_data, df_tune, "windows_minmax_tune_role_cs_summer", "role_cs_summer"
)
split_cs_autumn_minmax = splitRound(
    model_data, df_tune, "windows_minmax_tune_role_cs_autumn", "role_cs_autumn"
)

# Raw windows: the same unscaled input, with the train and val days of each role.
split_id_raw = splitRound(model_data, df_tune, "windows_raw", "role_id")
split_cs_winter_raw = splitRound(model_data, df_tune, "windows_raw", "role_cs_winter")
split_cs_spring_raw = splitRound(model_data, df_tune, "windows_raw", "role_cs_spring")
split_cs_summer_raw = splitRound(model_data, df_tune, "windows_raw", "role_cs_summer")
split_cs_autumn_raw = splitRound(model_data, df_tune, "windows_raw", "role_cs_autumn")


# ===============================================================================================
# 3. Parameter grid Transformer
# ===============================================================================================

param_distributions_transformer = {
    "d_model": [64, 128, 256],
    "d_ff": [256, 512],
    "n_heads": [8, 16],
    "n_layers": [1, 3],
}

batch_size = 128
learning_rate = 0.001
num_epochs = 100
patience = 10

# Draw the candidates once. Every round, scaler and seed uses this same list.
search_seed = 42

candidates_transformer = list(
    ParameterSampler(
        param_distributions_transformer,
        n_iter=5,
        random_state=search_seed,
    )
)


# ===============================================================================================
# 4. scoresPerHour: map the training classes back to the 24 hours
# ===============================================================================================


def scoresPerHour(model, X, classes):

    model.eval()
    scores = np.zeros((len(X), 24), dtype=np.float32)

    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            stop = start + batch_size
            inputs = torch.from_numpy(X[start:stop])
            probabilities = torch.softmax(model(inputs), dim=1).numpy()
            scores[start:stop, classes] = probabilities

    return scores


# ===============================================================================================
# 5. fitTransformer: train one candidate and keep the epoch with the lowest validation loss
# ===============================================================================================


def fitTransformer(split, params, seed, weight_name, file_history):

    torch.manual_seed(seed)
    y_train = split["y_train"]
    y_val = split["y_val"]
    classes = np.unique(y_train)

    # The output columns are the peak-hour classes present in the training days.
    y_encoded = np.searchsorted(classes, y_train)
    dataset = TensorDataset(
        torch.from_numpy(split["X_train"]),
        torch.from_numpy(y_encoded),
    )
    batches = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    weights = None
    if weight_name == "balanced":
        values = compute_class_weight("balanced", classes=classes, y=y_train)
        weights = torch.tensor(values, dtype=torch.float32)

    # NOTE: tsai places the position weights on the GPU of a Mac. The network stays on the CPU,
    #       as in the runs of the thesis.
    model = TST(
        c_in=split["X_train"].shape[1],
        c_out=len(classes),
        seq_len=24,
        **params,
    ).to("cpu")
    optimizer = torch.optim.RAdam(model.parameters(), lr=learning_rate)
    loss_function = torch.nn.CrossEntropyLoss(weight=weights)

    history = []
    best_loss = np.inf
    epochs_without_improvement = 0

    for epoch in range(num_epochs):
        model.train()

        for X_batch, y_batch in batches:
            optimizer.zero_grad()
            loss = loss_function(model(X_batch), y_batch)
            loss.backward()
            optimizer.step()

        train_scores = scoresPerHour(model, split["X_train"], classes)
        val_scores = scoresPerHour(model, split["X_val"], classes)

        train_recall = top_k_accuracy_score(
            y_train, train_scores, k=1, labels=np.arange(24)
        )
        val_recall = top_k_accuracy_score(y_val, val_scores, k=1, labels=np.arange(24))
        val_loss = log_loss(y_val, val_scores, labels=np.arange(24))

        history.append(
            {
                "epoch": epoch,
                "train_loss": log_loss(y_train, train_scores, labels=np.arange(24)),
                "val_loss": val_loss,
                "train_recall_at_1": train_recall,
                "val_recall_at_1": val_recall,
            }
        )

        # Early stopping follows the validation loss (was the validation recall).
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {
                name: value.detach().clone()
                for name, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            break

    pd.DataFrame(history).to_csv(file_history, index=False)
    model.load_state_dict(best_state)

    return model, classes


# ===============================================================================================
# 6. saveScores: save the 24 hourly predictions per day
# ===============================================================================================


def saveScores(scores, labels, dates, settings, filename):

    df_scores = pd.DataFrame(
        {
            "local_date": np.repeat(dates, 24),
            "hour": np.tile(np.arange(24), len(dates)),
            "score": scores.reshape(-1),
            "peak_hour": np.repeat(labels, 24),
        }
    )
    df_scores["is_peak"] = df_scores["hour"] == df_scores["peak_hour"]

    for key, value in settings.items():
        df_scores[key] = value

    df_scores.to_csv(filename, index=False)


# ===============================================================================================
# 7. randomSearchTuning: train every candidate with the seed of one round
# ===============================================================================================
# NOTE: called in block 8, once per seed.


def randomSearchTuning(split, candidates, settings, folder):

    rows = []

    for candidate, params in enumerate(candidates, start=1):
        model, classes = fitTransformer(
            split,
            params,
            settings["seed"],
            settings["class_weights"],
            folder + f"history_candidate{candidate}.csv",
        )

        train_scores = scoresPerHour(model, split["X_train"], classes)
        val_scores = scoresPerHour(model, split["X_val"], classes)

        row = dict(settings)
        row["candidate"] = candidate
        for key, value in params.items():
            row["param_" + key] = value

        for k in [1, 2]:
            row[f"train_recall_at_{k}"] = top_k_accuracy_score(
                split["y_train"], train_scores, k=k, labels=np.arange(24)
            )
            row[f"val_recall_at_{k}"] = top_k_accuracy_score(
                split["y_val"], val_scores, k=k, labels=np.arange(24)
            )

        row["gap_recall_at_1"] = row["train_recall_at_1"] - row["val_recall_at_1"]
        rows.append(row)

        # Save every candidate. The winner is only known after all five seeds (block 7b).
        torch.save(model.state_dict(), folder + f"candidate{candidate}_model.pth")

        saveScores(
            train_scores,
            split["y_train"],
            split["dates_train"],
            settings,
            folder + f"train_scores_candidate{candidate}.csv",
        )
        saveScores(
            val_scores,
            split["y_val"],
            split["dates_val"],
            settings,
            folder + f"validation_scores_candidate{candidate}.csv",
        )

        df_search = pd.DataFrame(rows)
        df_search.to_csv(folder + "search.csv", index=False)

    return df_search


# ===============================================================================================
# 7b. selectWinner: one candidate per round, chosen on the mean of the five seeds
# ===============================================================================================
# NOTE: every seed trains the same candidates, so the winner is only known after the last seed.
#       All five seeds continue with this one candidate.
# NOTE: called in block 8, once per round after the last seed.


def selectWinner(split, candidates, channels, runs):

    # Part 1 - the search tables of the five seeds below each other
    # runs --> one (settings, folder, df_search) per seed
    searches = []
    for settings, folder, df_search in runs:
        searches.append(df_search)
    df_all = pd.concat(searches, ignore_index=True)

    # Part 2 - the winner: the highest mean validation recall@1 over the seeds
    # Rounded, so equal means stay equal.
    mean_recall = df_all.groupby("candidate")["val_recall_at_1"].mean().round(10)

    # A tie keeps the first candidate. The candidates count from 1.
    best_candidate = int(mean_recall.idxmax())
    best_params = candidates[best_candidate - 1]

    classes = np.unique(split["y_train"])
    results = []

    # Part 3 - per seed: mark the winner, keep its files and run the permutations
    for settings, folder, df_search in runs:
        df_search["mean_val_recall_at_1"] = df_search["candidate"].map(mean_recall)
        df_search["selected"] = df_search["candidate"] == best_candidate
        df_search.to_csv(folder + "search.csv", index=False)

        # The files of the winner get the names that the permutations and the refit read.
        os.replace(
            folder + f"candidate{best_candidate}_model.pth", folder + "best_model.pth"
        )
        os.replace(
            folder + f"train_scores_candidate{best_candidate}.csv",
            folder + "train_scores.csv",
        )
        os.replace(
            folder + f"validation_scores_candidate{best_candidate}.csv",
            folder + "validation_scores.csv",
        )

        joblib.dump(
            {
                "settings": settings,
                "classes": classes,
                "channels": channels,
                "arch_config": best_params,
                "best_candidate": best_candidate,
                "model_file": "best_model.pth",
            },
            folder + "settings.joblib",
        )

        # Reload the selected network for the validation permutations.
        best_model = TST(
            c_in=len(channels), c_out=len(classes), seq_len=24, **best_params
        ).to("cpu")
        best_model.load_state_dict(
            torch.load(folder + "best_model.pth", weights_only=True)
        )

        def predictPermutation(windows):
            return scoresPerHour(best_model, windows, classes)

        savePermutationScores(
            predictPermutation,
            split["X_val"],
            split["y_val"],
            split["dates_val"],
            channels,
            folder,
            settings,
            n_repeats=10,
        )

        df_best = df_search.loc[df_search["selected"]].copy()
        df_best["permutation_repeats"] = 10
        df_best.to_csv(folder + "summary.csv", index=False)
        results.append(df_best)

    return pd.concat(results, ignore_index=True)


# ===============================================================================================
# 8. runRounds: use the prepared splits for every seed and class-weight option
# ===============================================================================================


def runRounds(rounds, channels, candidates, seeds, class_weights, folder_results):

    results = []

    for role, variant, split in rounds:
        for weight_name in class_weights:

            # Every seed trains exactly the same candidates in the same order.
            runs = []

            for seed in seeds:
                folder = folder_results + f"{role}_{variant}_seed{seed}_{weight_name}/"
                os.makedirs(folder)

                settings = {
                    "model": "TST",
                    "role": role,
                    "variant": variant,
                    "seed": seed,
                    "class_weights": weight_name,
                    "buffer_days": 26,
                    "selection_metric": "mean_recall_at_1",
                    "search_seed": search_seed,
                    "n_iter": len(candidates),
                    "max_epochs": num_epochs,
                    "early_stopping_monitor": "val_loss",
                }

                df_search = randomSearchTuning(split, candidates, settings, folder)
                runs.append((settings, folder, df_search))

            best = selectWinner(split, candidates, channels, runs)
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
    ("role_id", "standardised", split_id),
    ("role_cs_winter", "standardised", split_cs_winter),
    ("role_cs_spring", "standardised", split_cs_spring),
    ("role_cs_summer", "standardised", split_cs_summer),
    ("role_cs_autumn", "standardised", split_cs_autumn),
    ("role_id", "minmax", split_id_minmax),
    ("role_cs_winter", "minmax", split_cs_winter_minmax),
    ("role_cs_spring", "minmax", split_cs_spring_minmax),
    ("role_cs_summer", "minmax", split_cs_summer_minmax),
    ("role_cs_autumn", "minmax", split_cs_autumn_minmax),
]

# NOTE: for a short trial run use rounds[:1], two seeds, candidates_transformer[:2] and
#       num_epochs = 3 in block 3. Give the trial its own results folder, because the full
#       run stops when a folder already exists.
results_tf = runRounds(
    rounds,
    model_data["channels"],
    candidates_transformer,
    [42, 555, 666, 777, 888],
    ["no_weights", "balanced"],
    folder_project + "results/TF_tune_five_seeds/",
)
