import os
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from aeon.classification.deep_learning import IndividualInceptionClassifier
from joblib.externals.loky import ProcessPoolExecutor
from sklearn.metrics import top_k_accuracy_score
from sklearn.model_selection import ParameterSampler
from sklearn.utils.class_weight import compute_class_weight

from permutation_importance import savePermutationScores

# ===============================================================================================
# 1. readModelData: the prepared windows, labels and split roles saved by preprocess_05_scaling
# ===============================================================================================


def readModelData(folder, file_windows, file_tune, file_refit):

    # load every array of the npz into a dict, with the same names as in preprocess_05_scaling
    with np.load(folder + file_windows) as data:
        arrays = {}
        for name in data.files:
            arrays[name] = data[name]

    # the roles per day for every round, same row order as the windows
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
# 2. splitRound: train and validation (tune), train and test (refit) for one round and one variant
# ===============================================================================================
# Select the days of one round with its role column (role_id or role_cs_<season>).
# Days without a train, val or test role are left out.


def splitRound(model_data, df_tune, df_refit, role_tune, role_refit, col_role):

    # windows --> days, channels, hours
    window_tune = model_data[role_tune]
    window_refit = model_data[role_refit]
    labels = model_data["labels"]
    dates = model_data["dates"]

    # Part 1 - Tune: train and val
    mask_tune_train = df_tune[col_role].to_numpy() == "train"
    mask_tune_val = df_tune[col_role].to_numpy() == "val"

    # Part 2 - Refit: train and test
    mask_refit_train = df_refit[col_role].to_numpy() == "train"
    mask_refit_test = df_refit[col_role].to_numpy() == "test"

    return {
        "window_tune_train": window_tune[mask_tune_train],
        "labels_tune_train": labels[mask_tune_train],
        "dates_tune_train": dates[mask_tune_train],
        "window_tune_val": window_tune[mask_tune_val],
        "labels_tune_val": labels[mask_tune_val],
        "dates_tune_val": dates[mask_tune_val],
        "window_refit_train": window_refit[mask_refit_train],
        "labels_refit_train": labels[mask_refit_train],
        "window_refit_test": window_refit[mask_refit_test],
        "labels_refit_test": labels[mask_refit_test],
        "dates_refit_test": dates[mask_refit_test],
        "seasons_refit_test": df_refit["seasons"].to_numpy()[mask_refit_test],
    }


# Standardised: each round has its own prepared tune and refit windows.

split_id = splitRound(
    model_data,
    df_tune,
    df_refit,
    "windows_scaled_tune_role_id",
    "windows_scaled_refit_role_id",
    "role_id",
)
split_cs_winter = splitRound(
    model_data,
    df_tune,
    df_refit,
    "windows_scaled_tune_role_cs_winter",
    "windows_scaled_refit_role_cs_winter",
    "role_cs_winter",
)
split_cs_spring = splitRound(
    model_data,
    df_tune,
    df_refit,
    "windows_scaled_tune_role_cs_spring",
    "windows_scaled_refit_role_cs_spring",
    "role_cs_spring",
)
split_cs_summer = splitRound(
    model_data,
    df_tune,
    df_refit,
    "windows_scaled_tune_role_cs_summer",
    "windows_scaled_refit_role_cs_summer",
    "role_cs_summer",
)
split_cs_autumn = splitRound(
    model_data,
    df_tune,
    df_refit,
    "windows_scaled_tune_role_cs_autumn",
    "windows_scaled_refit_role_cs_autumn",
    "role_cs_autumn",
)


# Instance normalisation: same prepared windows, different days for each round.

split_id_instance = splitRound(
    model_data,
    df_tune,
    df_refit,
    "windows_instance_normalisation",
    "windows_instance_normalisation",
    "role_id",
)
split_cs_winter_instance = splitRound(
    model_data,
    df_tune,
    df_refit,
    "windows_instance_normalisation",
    "windows_instance_normalisation",
    "role_cs_winter",
)
split_cs_spring_instance = splitRound(
    model_data,
    df_tune,
    df_refit,
    "windows_instance_normalisation",
    "windows_instance_normalisation",
    "role_cs_spring",
)
split_cs_summer_instance = splitRound(
    model_data,
    df_tune,
    df_refit,
    "windows_instance_normalisation",
    "windows_instance_normalisation",
    "role_cs_summer",
)
split_cs_autumn_instance = splitRound(
    model_data,
    df_tune,
    df_refit,
    "windows_instance_normalisation",
    "windows_instance_normalisation",
    "role_cs_autumn",
)


# Minmax: each round has its own prepared tune and refit windows.

split_id_minmax = splitRound(
    model_data,
    df_tune,
    df_refit,
    "windows_minmax_tune_role_id",
    "windows_minmax_refit_role_id",
    "role_id",
)
split_cs_winter_minmax = splitRound(
    model_data,
    df_tune,
    df_refit,
    "windows_minmax_tune_role_cs_winter",
    "windows_minmax_refit_role_cs_winter",
    "role_cs_winter",
)
split_cs_spring_minmax = splitRound(
    model_data,
    df_tune,
    df_refit,
    "windows_minmax_tune_role_cs_spring",
    "windows_minmax_refit_role_cs_spring",
    "role_cs_spring",
)
split_cs_summer_minmax = splitRound(
    model_data,
    df_tune,
    df_refit,
    "windows_minmax_tune_role_cs_summer",
    "windows_minmax_refit_role_cs_summer",
    "role_cs_summer",
)
split_cs_autumn_minmax = splitRound(
    model_data,
    df_tune,
    df_refit,
    "windows_minmax_tune_role_cs_autumn",
    "windows_minmax_refit_role_cs_autumn",
    "role_cs_autumn",
)


# Raw: same unscaled windows, different days for each round.

split_id_raw = splitRound(
    model_data,
    df_tune,
    df_refit,
    "windows_raw",
    "windows_raw",
    "role_id",
)
split_cs_winter_raw = splitRound(
    model_data,
    df_tune,
    df_refit,
    "windows_raw",
    "windows_raw",
    "role_cs_winter",
)
split_cs_spring_raw = splitRound(
    model_data,
    df_tune,
    df_refit,
    "windows_raw",
    "windows_raw",
    "role_cs_spring",
)
split_cs_summer_raw = splitRound(
    model_data,
    df_tune,
    df_refit,
    "windows_raw",
    "windows_raw",
    "role_cs_summer",
)
split_cs_autumn_raw = splitRound(
    model_data,
    df_tune,
    df_refit,
    "windows_raw",
    "windows_raw",
    "role_cs_autumn",
)


# ===============================================================================================
# 3. Parameter grid InceptionTime
# ===============================================================================================
# NOTE: one dict per (depth, kernel_size, n_conv_per_layer) set, so random search never mixes
#       a depth with a kernel that is too short.
# NOTE: two kernel options per depth.
#       a. smallest k with RF = 1 + depth * (k - 1) >= 24, two filter lengths
#       b. k = 8, three filter lengths 8, 4, 2
# NOTE: n_epochs is the maximum and the same for every candidate. Early stopping can end
#       training sooner, so n_epochs is no part of the grid.

param_distributions_inception_time = [
    # depth 4
    {
        "depth": [4],
        "kernel_size": [7],
        "n_conv_per_layer": [2],  # lengths 7, 3, RF 25
    },
    {
        "depth": [4],
        "kernel_size": [8],
        "n_conv_per_layer": [3],  # lengths 8, 4, 2, RF 29
    },
    # depth 5
    {
        "depth": [5],
        "kernel_size": [6],
        "n_conv_per_layer": [2],  # lengths 6, 3, RF 26
    },
    {
        "depth": [5],
        "kernel_size": [8],
        "n_conv_per_layer": [3],  # lengths 8, 4, 2, RF 36
    },
    # depth 6
    {
        "depth": [6],
        "kernel_size": [5],
        "n_conv_per_layer": [2],  # lengths 5, 2, RF 25
    },
    {
        "depth": [6],
        "kernel_size": [8],
        "n_conv_per_layer": [3],  # lengths 8, 4, 2, RF 43
    },
]

n_classifiers = 5
n_filters = 32
batch_size = 64
n_epochs = 200
early_stopping_monitor = "val_loss"  # was "val_recall_at_1" with mode "max"
early_stopping_mode = "min"
early_stopping_patience = 10

# Draw the candidates once. Every round, scaler and seed uses this same list.
search_seed = 42

candidates_inception_time = list(
    ParameterSampler(
        param_distributions_inception_time,
        n_iter=5,
        random_state=search_seed,
    )
)


# ===============================================================================================
# 4. scoresPerHour: put the network probabilities back on the 24 hours of the day
# ===============================================================================================
# A training round can have fewer than 24 different peak-hour labels. The network returns one
# column per training class. A missing hour keeps a score of 0.


def scoresPerHour(model, inputs, classes):

    scores = np.zeros((len(inputs), 24), dtype=np.float32)

    for start in range(0, len(inputs), batch_size):
        stop = start + batch_size
        scores[start:stop, classes] = model(inputs[start:stop], training=False).numpy()

    return scores


# ===============================================================================================
# 5. fitMember: train one network and save the loss and recall of every epoch
# ===============================================================================================


def fitMember(
    X_train, y_train, X_val, y_val, classes, weights, params, seed, file_history
):

    # peak hours --> class positions 0, 1, 2, ... for Keras
    y_encoded = np.searchsorted(classes, y_train)
    y_onehot = tf.keras.utils.to_categorical(y_encoded, len(classes))

    inception_time = IndividualInceptionClassifier(
        depth=params["depth"],
        kernel_size=params["kernel_size"],
        n_conv_per_layer=params["n_conv_per_layer"],
        use_bottleneck=True,  # [source] about half the parameters, Fawaz section 6.2
        use_residual=True,
        n_filters=n_filters,
        optimizer="Adam",
        random_state=seed,
    )
    model = inception_time.build_model(X_train.shape[1:], len(classes))

    # Use the same 24 hours for both curves, including hours absent from training.
    train_labels = tf.keras.utils.to_categorical(y_train, 24)
    val_labels = tf.keras.utils.to_categorical(y_val, 24)

    def logEpoch(epoch, logs):

        train_scores = scoresPerHour(model, X_train, classes)
        val_scores = scoresPerHour(model, X_val, classes)

        # train_loss and val_loss are unweighted so the two curves are comparable.
        # Keras also writes the actual training objective in the column "loss".
        train_loss = tf.keras.losses.categorical_crossentropy(
            train_labels, train_scores
        )
        val_loss = tf.keras.losses.categorical_crossentropy(val_labels, val_scores)

        logs["member_seed"] = seed
        logs["network_seed"] = inception_time.random_state_
        logs["train_loss"] = float(tf.reduce_mean(train_loss))
        logs["val_loss"] = float(tf.reduce_mean(val_loss))
        logs["train_recall_at_1"] = top_k_accuracy_score(
            y_train, train_scores, k=1, labels=np.arange(24)
        )
        logs["val_recall_at_1"] = top_k_accuracy_score(
            y_val, val_scores, k=1, labels=np.arange(24)
        )

    # Calculate the validation loss and recall before EarlyStopping reads them.
    callbacks = [
        tf.keras.callbacks.LambdaCallback(on_epoch_end=logEpoch),
        tf.keras.callbacks.EarlyStopping(
            monitor=early_stopping_monitor,
            mode=early_stopping_mode,
            patience=early_stopping_patience,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="loss",
            factor=0.5,
            patience=50,
            min_lr=0.0001,
        ),
        tf.keras.callbacks.CSVLogger(file_history),
    ]

    model.fit(
        X_train,
        y_onehot,
        class_weight=weights,
        epochs=n_epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=0,
    )

    return model


# ===============================================================================================
# 6. saveScores: one row per day and hour for the selected ensemble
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
# 7. trainCandidate: train the five networks of one candidate and average their hourly scores
# ===============================================================================================


def trainCandidate(
    X_train,
    y_train,
    dates_train,
    X_val,
    y_val,
    dates_val,
    params,
    candidate,
    settings,
    folder,
):

    classes = np.unique(y_train)

    # Class weights come from the training days of this round.
    weights = None
    if settings["class_weights"] == "balanced":
        values = compute_class_weight("balanced", classes=classes, y=y_train)
        weights = dict(enumerate(values))

    models = []
    train_scores = np.zeros((len(y_train), 24))
    val_scores = np.zeros((len(y_val), 24))
    rng = np.random.RandomState(settings["seed"])

    for member in range(n_classifiers):
        tf.keras.backend.clear_session()
        member_seed = int(rng.randint(0, np.iinfo(np.int32).max))
        file_history = folder + f"history_candidate{candidate}_member{member}.csv"

        model = fitMember(
            X_train,
            y_train,
            X_val,
            y_val,
            classes,
            weights,
            params,
            member_seed,
            file_history,
        )
        models.append(model)

        train_scores += scoresPerHour(model, X_train, classes) / n_classifiers
        val_scores += scoresPerHour(model, X_val, classes) / n_classifiers

    result = dict(settings)
    result["candidate"] = candidate
    result["params"] = str(params)
    for key, value in params.items():
        result["param_" + key] = value

    for k in [1, 2]:
        result[f"train_recall_at_{k}"] = top_k_accuracy_score(
            y_train, train_scores, k=k, labels=np.arange(24)
        )
        result[f"val_recall_at_{k}"] = top_k_accuracy_score(
            y_val, val_scores, k=k, labels=np.arange(24)
        )
    result["gap_recall_at_1"] = result["train_recall_at_1"] - result["val_recall_at_1"]

    # Save every candidate. The winner is only known after all five seeds (block 8b).
    for member, model in enumerate(models):
        model.save(folder + f"candidate{candidate}_member_{member}.keras")

    saveScores(
        train_scores,
        y_train,
        dates_train,
        settings,
        folder + f"train_scores_candidate{candidate}.csv",
    )
    saveScores(
        val_scores,
        y_val,
        dates_val,
        settings,
        folder + f"validation_scores_candidate{candidate}.csv",
    )

    return result


# ===============================================================================================
# 7b. validationImportance: permutation scores on the validation days of the selected ensemble
# ===============================================================================================


def validationImportance(windows, labels, dates, channels, classes, folder, settings):

    models = []
    for member in range(n_classifiers):
        model = tf.keras.models.load_model(
            folder + f"member_{member}.keras", compile=False
        )
        models.append(model)

    def predictPermutation(windows):

        # aeon windows: days, channels, hours --> Keras: days, hours, channels
        inputs = windows.transpose(0, 2, 1)
        scores = np.zeros((len(inputs), 24))

        for model in models:
            scores += scoresPerHour(model, inputs, classes) / n_classifiers

        return scores

    savePermutationScores(
        predictPermutation,
        windows,
        labels,
        dates,
        channels,
        folder,
        settings,
        n_repeats=10,
    )


# ===============================================================================================
# 8. randomSearchTuning: train every candidate with the seed of one round
# ===============================================================================================
# NOTE: called in block 9, once per seed.


def randomSearchTuning(split, candidates, settings, folder):

    X_train = split["window_tune_train"].transpose(0, 2, 1)
    X_val = split["window_tune_val"].transpose(0, 2, 1)
    y_train = split["labels_tune_train"]
    y_val = split["labels_tune_val"]

    results = []

    for candidate, params in enumerate(candidates):
        print(folder, "candidate", candidate + 1, "of", len(candidates), flush=True)

        # A fresh process per candidate releases its TensorFlow memory before the next one.
        with ProcessPoolExecutor(max_workers=1) as process:
            result = process.submit(
                trainCandidate,
                X_train,
                y_train,
                split["dates_tune_train"],
                X_val,
                y_val,
                split["dates_tune_val"],
                params,
                candidate,
                settings,
                folder,
            ).result()

        results.append(result)

        df_search = pd.DataFrame(results)
        df_search.to_csv(folder + "search.csv", index=False)

    return df_search


# ===============================================================================================
# 8b. selectWinner: one candidate per round, chosen on the mean of the five seeds
# ===============================================================================================
# NOTE: every seed trains the same candidates, so the winner is only known after the last seed.
#       All five seeds continue with this one candidate.
# NOTE: called in block 9, once per round after the last seed.


def selectWinner(split, channels, runs):

    # Part 1 - the search tables of the five seeds below each other
    # runs --> one (settings, folder, df_search) per seed
    searches = []
    for settings, folder, df_search in runs:
        searches.append(df_search)
    df_all = pd.concat(searches, ignore_index=True)

    # Part 2 - the winner: the highest mean validation recall@1 over the seeds
    # Rounded, so equal means stay equal.
    mean_recall = df_all.groupby("candidate")["val_recall_at_1"].mean().round(10)

    # A tie keeps the first candidate.
    best = mean_recall.idxmax()

    y_train = split["labels_tune_train"]
    y_val = split["labels_tune_val"]
    results = []

    # Part 3 - per seed: mark the winner, keep its files and run the permutations
    for settings, folder, df_search in runs:
        df_search["mean_val_recall_at_1"] = df_search["candidate"].map(mean_recall)
        df_search["selected"] = df_search["candidate"] == best
        df_search.to_csv(folder + "search.csv", index=False)

        # The files of the winner get the names that validationImportance and the refit read.
        for member in range(n_classifiers):
            os.replace(
                folder + f"candidate{best}_member_{member}.keras",
                folder + f"member_{member}.keras",
            )
        os.replace(
            folder + f"train_scores_candidate{best}.csv", folder + "train_scores.csv"
        )
        os.replace(
            folder + f"validation_scores_candidate{best}.csv",
            folder + "validation_scores.csv",
        )

        # Only the selected ensemble is used for the 10 validation permutations.
        with ProcessPoolExecutor(max_workers=1) as process:
            process.submit(
                validationImportance,
                split["window_tune_val"],
                y_val,
                split["dates_tune_val"],
                channels,
                np.unique(y_train),
                folder,
                settings,
            ).result()

        df_best = df_search.loc[df_search["selected"]].copy()
        df_best["permutation_repeats"] = 10
        df_best.to_csv(folder + "summary.csv", index=False)
        results.append(df_best)

    return pd.concat(results, ignore_index=True)


# ===============================================================================================
# 9. runRounds: use the named splits from block 2 for each seed and class-weight option
# ===============================================================================================


def runRounds(rounds, channels, candidates, seeds, class_weights, folder_results):

    results = []

    for col_role, variant, split in rounds:
        for weight_name in class_weights:

            # Every seed trains exactly the same candidates in the same order.
            runs = []

            for seed in seeds:
                name = f"{col_role}_{variant}_seed{seed}_{weight_name}"
                folder = folder_results + name + "/"
                os.makedirs(folder, exist_ok=False)

                settings = {
                    "model": "inception_time",
                    "role": col_role,
                    "variant": variant,
                    "seed": seed,
                    "class_weights": weight_name,
                    "buffer_days": 26,
                    "feature_set": "full",
                    "selection_metric": "mean_recall_at_1",
                    "search_seed": search_seed,
                    "n_iter": len(candidates),
                    "n_classifiers": n_classifiers,
                    "max_epochs": n_epochs,
                    "early_stopping_monitor": early_stopping_monitor,
                    "n_features": split["window_tune_train"].shape[1],
                    "n_train_days": len(split["labels_tune_train"]),
                    "n_val_days": len(split["labels_tune_val"]),
                }

                df_search = randomSearchTuning(split, candidates, settings, folder)
                runs.append((settings, folder, df_search))

            best = selectWinner(split, channels, runs)
            results.append(best)

    return pd.concat(results, ignore_index=True)


# Use the results of the splitRound calls above. The order is the order of importance:
# raw, instance normalisation, standardised, minmax.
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

# NOTE: for a short trial run use rounds[:1], two seeds, candidates_inception_time[:2] and
#       n_epochs = 3 in block 3. Give the trial its own results folder, because the full
#       run stops when a folder already exists.
results_tune = runRounds(
    rounds,
    model_data["channels"],
    candidates_inception_time,
    [42, 555, 666, 777, 888],
    ["no_weights", "balanced"],
    folder_project + "results/IT_tune_five_seeds/",
)

print(results_tune)
