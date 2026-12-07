from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from aeon.classification.deep_learning import IndividualInceptionClassifier
from joblib.externals.loky import ProcessPoolExecutor

from permutation_importance import saveTestPermutationScores
from refit_common import readPlan, readSettings, resultFolder, rounds, saveResults, splitWindows


# ===============================================================================================
# 1. fitMember: use the member seed from development and the epoch count of the winner
# ===============================================================================================


def fitMember(X_train, y_train, classes, settings, member, folder):

    member_seed = int(settings[f"member_seed{member}"])
    # one epoch count for all five seeds and members, the median of the winner (refit_plan)
    epochs = int(settings["refit_epochs"])
    encoded = np.searchsorted(classes, y_train)
    labels = tf.keras.utils.to_categorical(encoded, len(classes))

    inception = IndividualInceptionClassifier(
        depth=int(settings["param_depth"]),
        kernel_size=int(settings["param_kernel_size"]),
        n_conv_per_layer=int(settings["param_n_conv_per_layer"]),
        use_bottleneck=True,
        use_residual=True,
        n_filters=32,
        optimizer="Adam",
        random_state=member_seed,
    )
    model = inception.build_model(X_train.shape[1:], len(classes))

    callbacks = [
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="loss", factor=0.5, patience=50, min_lr=0.0001
        ),
        tf.keras.callbacks.CSVLogger(folder + f"history_member{member}.csv"),
    ]
    model.fit(X_train, labels, epochs=epochs, batch_size=64, callbacks=callbacks, verbose=0)
    return model


# ===============================================================================================
# 2. scoresPerHour, testImportance and refitRound: average the five networks on the 24-hour scale
# ===============================================================================================


def scoresPerHour(model, X, classes):

    scores = np.zeros((len(X), 24), dtype=np.float32)
    for start in range(0, len(X), 64):
        stop = start + 64
        scores[start:stop, classes] = model(X[start:stop], training=False).numpy()
    return scores


def testImportance(split, classes, folder, settings):

    # NOTE: called in refitRound, after saveResults has written test_scores.csv.
    models = []
    for member in range(5):
        model = tf.keras.models.load_model(
            folder + f"member_{member}.keras", compile=False
        )
        models.append(model)

    def predictPermutation(windows):

        # aeon windows: days, channels, hours --> Keras: days, hours, channels
        inputs = windows.transpose(0, 2, 1)
        scores = np.zeros((len(inputs), 24))

        for model in models:
            scores += scoresPerHour(model, inputs, classes) / 5

        return scores

    # ID is scored on all test days and per season, a CS round on its own season.
    saveTestPermutationScores(
        predictPermutation,
        split["X_test"],
        split["y_test"],
        split["dates_test"],
        split["channels"],
        folder,
        settings,
        n_repeats=10,
    )


def refitRound(split, settings, folder):

    # Keras takes days, hours, channels.
    X_train = split["X_train"].transpose(0, 2, 1)
    X_test = split["X_test"].transpose(0, 2, 1)
    y_train = split["y_train"]
    classes = np.unique(y_train)

    train_scores = np.zeros((len(X_train), 24))
    test_scores = np.zeros((len(X_test), 24))
    fit_seconds = 0.0
    score_seconds = 0.0
    model_files = []

    for member in range(5):
        tf.keras.backend.clear_session()
        start = perf_counter()
        model = fitMember(X_train, y_train, classes, settings, member, folder)
        fit_seconds += perf_counter() - start

        start = perf_counter()
        train_scores += scoresPerHour(model, X_train, classes) / 5
        test_scores += scoresPerHour(model, X_test, classes) / 5
        score_seconds += perf_counter() - start

        filename = f"member_{member}.keras"
        model.save(folder + filename)
        model_files.append(filename)
        del model

    joblib.dump({
        "classes": classes, "channels": split["channels"], "window_key": split["window_key"],
        "settings": settings, "model_files": model_files,
    }, folder + "settings.joblib")
    saveResults(split, settings, train_scores, test_scores, classes,
                fit_seconds, score_seconds, folder)

    # 10 permutations per feature group on the test days of this refit
    testImportance(split, classes, folder, settings)


# ===============================================================================================
# 3. runRounds: one ensemble per seed, in a fresh worker as in development
# ===============================================================================================


def runRounds(data, df_refit, df_plan, rounds, seeds, folder_results):

    for role, variant, window_key in rounds:
        split = splitWindows(data, df_refit, window_key, role)
        for seed in seeds:
            settings = readSettings(df_plan, role, variant, seed)
            folder = resultFolder(folder_results, role, variant, seed)
            print(folder, flush=True)
            with ProcessPoolExecutor(max_workers=1) as process:
                process.submit(refitRound, split, settings, folder).result()


# NOTE: the project folder is read from the place of this script (models),
#       so the same script runs on every pc.
folder_project = Path(__file__).resolve().parents[1].as_posix() + "/"

df_refit = pd.read_parquet(
    folder_project + "data/models/dataset_thesis_polish_grid_split_refit_five_seeds.parquet"
)

df_plan = readPlan(
    folder_project + "results/",
    "refit_plan_five_seeds.csv",
    "inception_time",
)

with np.load(
    folder_project + "data/models/deeplearning_windows_models_five_seeds.npz"
) as data:
    runRounds(
        data,
        df_refit,
        df_plan,
        rounds,
        [42, 555, 666, 777, 888],
        folder_project + "results/IT_refit_five_seeds/",
    )
