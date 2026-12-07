from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader, TensorDataset
from tsai.models.TST import TST

from permutation_importance import saveTestPermutationScores
from refit_common import readPlan, readSettings, resultFolder, rounds, saveResults, splitWindows


# ===============================================================================================
# 1. fitTransformer: the same training as in tune_transformer.py, for a fixed number of epochs
# ===============================================================================================
# NOTE: the refit has no validation days, so there is no early stopping. Every seed trains for
#       the epoch count of the winner (refit_plan).


def fitTransformer(split, settings, classes):

    torch.manual_seed(int(settings["seed"]))
    X_train = split["X_train"]
    y_train = split["y_train"]
    arch_config = {
        "d_model": int(settings["param_d_model"]),
        "d_ff": int(settings["param_d_ff"]),
        "n_heads": int(settings["param_n_heads"]),
        "n_layers": int(settings["param_n_layers"]),
    }

    # The output columns are the peak-hour classes present in the training days.
    y_encoded = np.searchsorted(classes, y_train)
    dataset = TensorDataset(
        torch.from_numpy(X_train),
        torch.from_numpy(y_encoded),
    )
    batches = DataLoader(dataset, batch_size=128, shuffle=True)

    # NOTE: tsai places the position weights on the GPU of a Mac. The network stays on the CPU,
    #       as in the runs of the thesis.
    model = TST(
        c_in=X_train.shape[1],
        c_out=len(classes),
        seq_len=24,
        **arch_config,
    ).to("cpu")
    optimizer = torch.optim.RAdam(model.parameters(), lr=0.001)
    loss_function = torch.nn.CrossEntropyLoss()

    for epoch in range(int(settings["refit_epochs"])):
        model.train()

        for X_batch, y_batch in batches:
            optimizer.zero_grad()
            loss = loss_function(model(X_batch), y_batch)
            loss.backward()
            optimizer.step()

    return model, arch_config


# ===============================================================================================
# 2. scoresPerHour: map each network output back to the original hour
# ===============================================================================================


def scoresPerHour(network, X, classes):

    network.eval()
    scores = np.zeros((len(X), 24), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(X), 128):
            stop = start + 128
            inputs = torch.from_numpy(X[start:stop])
            probabilities = torch.softmax(network(inputs), dim=1).cpu().numpy()
            scores[start:stop, classes] = probabilities
    return scores


# ===============================================================================================
# 3. runRounds: refit one Transformer for each row of the plan
# ===============================================================================================


def runRounds(data, df_refit, df_plan, rounds, seeds, folder_results):

    for role, variant, window_key in rounds:
        split = splitWindows(data, df_refit, window_key, role)
        classes = np.unique(split["y_train"])

        for seed in seeds:
            settings = readSettings(df_plan, role, variant, seed)
            folder = resultFolder(folder_results, role, variant, seed)
            print(folder, flush=True)

            start = perf_counter()
            network, arch_config = fitTransformer(split, settings, classes)
            fit_seconds = perf_counter() - start

            start = perf_counter()
            train_scores = scoresPerHour(network, split["X_train"], classes)
            test_scores = scoresPerHour(network, split["X_test"], classes)
            score_seconds = perf_counter() - start

            torch.save(network.state_dict(), folder + "model_refit.pth")
            joblib.dump({
                "classes": classes, "channels": split["channels"],
                "window_key": window_key, "arch_config": arch_config,
                "settings": settings, "model_file": "model_refit.pth",
            }, folder + "settings.joblib")

            saveResults(split, settings, train_scores, test_scores, classes,
                        fit_seconds, score_seconds, folder)

            # 10 permutations per feature group on the test days of this refit.
            # ID is scored on all test days and per season, a CS round on its own season.
            def predictPermutation(windows):
                return scoresPerHour(network, windows, classes)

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


# NOTE: the project folder is read from the place of this script (models),
#       so the same script runs on every pc.
folder_project = Path(__file__).resolve().parents[1].as_posix() + "/"

df_refit = pd.read_parquet(
    folder_project + "data/models/dataset_thesis_polish_grid_split_refit_five_seeds.parquet"
)

df_plan = readPlan(
    folder_project + "results/",
    "refit_plan_five_seeds.csv",
    "TST",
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
        folder_project + "results/TST_refit_five_seeds/",
    )
