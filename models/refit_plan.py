from pathlib import Path

import numpy as np
import pandas as pd

# NOTE: the project folder is read from the place of this script (models),
#       so the same script runs on every pc.
folder_project = Path(__file__).resolve().parents[1].as_posix() + "/"

# ===============================================================================================
# 1. readModelData: read the five development candidates for RF, TST and InceptionTime
# ===============================================================================================


def readModelData(file_rf, file_tst, file_it):

    df_rf = pd.read_csv(file_rf).reset_index(drop=True)
    df_tst = pd.read_csv(file_tst).reset_index(drop=True)
    df_it = pd.read_csv(file_it).reset_index(drop=True)

    return df_rf, df_tst, df_it


# ===============================================================================================
# 2. readWinner: keep the selected candidate and its settings for one round and seed
# ===============================================================================================


def readWinner(df_search, file_search):

    # The tuning script marked one winner, chosen on the mean of the five seeds.
    selected = df_search.loc[df_search["selected"]]
    if len(selected) != 1:
        raise ValueError(f"Expected one selected candidate in {file_search}")
    best = selected.index[0]

    columns = ["model", "role", "variant", "seed", "class_weights", "buffer_days"]
    row = df_search.loc[best, columns].to_dict()

    row["candidate"] = int(df_search.loc[best, "candidate"])
    row["val_recall_at_1"] = df_search.loc[best, "val_recall_at_1"]
    row["source_file"] = file_search
    for column in df_search.columns:
        if column.startswith("param_"):
            row[column] = df_search.loc[best, column]

    return row


# ===============================================================================================
# 3. bestEpoch: count the epochs up to the lowest validation loss
# ===============================================================================================


def bestEpoch(df_history):

    # One row per completed epoch. The same quantity as early stopping follows.
    df_history = df_history.reset_index(drop=True)
    best = df_history["val_loss"].idxmin()
    return best + 1


# ===============================================================================================
# 4. runRounds: read the winner for each named round and seed
# ===============================================================================================
# NOTE: the five seeds of one round share the same winner. The refit has no validation days,
#       so all five seeds also get one epoch count: the median best epoch of the winner.
#       TST has 5 best epochs per round, InceptionTime has 25 (five seeds x five members).


def runRounds(rounds, seeds, folder_rf, folder_tst, folder_it):

    results = []

    for role, variant in rounds:

        rows_tst = []
        rows_it = []
        epochs_tst = []
        epochs_it = []

        for seed in seeds:
            name = f"{role}_{variant}_seed{seed}_no_weights/"
            file_rf = folder_rf + name + "search.csv"
            file_tst = folder_tst + name + "search.csv"
            file_it = folder_it + name + "search.csv"

            df_rf, df_tst, df_it = readModelData(file_rf, file_tst, file_it)

            best_rf = readWinner(df_rf, file_rf)
            results.append(best_rf)

            best_tst = readWinner(df_tst, file_tst)
            candidate = best_tst["candidate"]
            file_history = folder_tst + name + f"history_candidate{candidate}.csv"
            df_history = pd.read_csv(file_history)
            best_tst["best_epoch"] = bestEpoch(df_history)
            epochs_tst.append(best_tst["best_epoch"])
            rows_tst.append(best_tst)

            best_it = readWinner(df_it, file_it)
            candidate = best_it["candidate"]
            for member in range(5):
                file_history = folder_it + name + f"history_candidate{candidate}_member{member}.csv"
                df_history = pd.read_csv(file_history)
                best_it[f"best_epoch_member{member}"] = bestEpoch(df_history)
                best_it[f"member_seed{member}"] = df_history["member_seed"].drop_duplicates().item()
                best_it[f"network_seed{member}"] = df_history["network_seed"].drop_duplicates().item()
                epochs_it.append(best_it[f"best_epoch_member{member}"])
            rows_it.append(best_it)

        # One epoch count for the five refits of this round.
        for row in rows_tst:
            row["refit_epochs"] = int(np.median(epochs_tst))
            results.append(row)
        for row in rows_it:
            row["refit_epochs"] = int(np.median(epochs_it))
            results.append(row)

    df_plan = pd.DataFrame(results).convert_dtypes()

    # Every seed of one round must have the same winner.
    n_winners = df_plan.groupby(["model", "role", "variant"])["candidate"].nunique()
    if (n_winners != 1).any():
        raise ValueError("The seeds of one round have different winners")

    return df_plan


# NOTE: the refit only uses instance normalisation, the scaling chosen on validation.
rounds = [
    ("role_id", "instance_normalisation"),
    ("role_cs_winter", "instance_normalisation"),
    ("role_cs_spring", "instance_normalisation"),
    ("role_cs_summer", "instance_normalisation"),
    ("role_cs_autumn", "instance_normalisation"),
]

df_plan = runRounds(
    rounds,
    [42, 555, 666, 777, 888],
    folder_project + "results/RF_tune_five_seeds/",
    folder_project + "results/TF_tune_five_seeds/",
    folder_project + "results/IT_tune_five_seeds/",
)

df_plan.to_csv(folder_project + "results/refit_plan_five_seeds.csv", index=False)
