import os

import pandas as pd

from paths import repoRoot

# pd.set_option("display.float_format", "{:.2f}".format)

# ===============================================================================================
# 0. Folders and the order of the rounds
# ===============================================================================================
# NOTE: reads the results of the five-seed runs (models). Every round has one
#       winner, chosen on the mean validation top-1 accuracy of the five seeds.

folder_results = repoRoot() + "results/"
folder_output = repoRoot() + "results/evaluation/"
os.makedirs(folder_output, exist_ok=True)

seeds = [42, 555, 666, 777, 888]
roles = [
    "role_id",
    "role_cs_winter",
    "role_cs_spring",
    "role_cs_summer",
    "role_cs_autumn",
]
variants = ["raw", "instance_normalisation", "standardised", "minmax"]


# ===============================================================================================
# 1. loadSearch: the search tables of every round and seed for one model
# ===============================================================================================


def loadSearch(folder_tune, roles, variants, seeds):
    list1 = []

    # loop through each role, variant and seed
    for role in roles:
        for variant in variants:
            for seed in seeds:
                folder = f"{role}_{variant}_seed{seed}_no_weights/"
                df = pd.read_csv(folder_tune + folder + "search.csv")
                list1.append(df)

    return pd.concat(list1, ignore_index=True)


df_search_rf = loadSearch(
    folder_results + "RF_tune_five_seeds/", roles, variants, seeds
)
df_search_tf = loadSearch(
    folder_results + "TF_tune_five_seeds/", roles, variants, seeds
)
df_search_it = loadSearch(
    folder_results + "IT_tune_five_seeds/", roles, variants, seeds
)


# ===============================================================================================
# 2. winnerTable: the selected setting of every round, with its mean over the five seeds
# ===============================================================================================
# NOTE: all scores are in percent. gap = training top-1 minus validation top-1.


def winnerTable(df_search):

    # the winner is the same candidate in all five seeds of a round
    df_winner = df_search.loc[df_search["selected"]]
    cols_param = [col for col in df_search.columns if col.startswith("param_")]

    df_table = (
        df_winner.groupby(
            ["model", "role", "variant", "candidate"] + cols_param, sort=False
        )
        .agg(
            train_top1=("train_recall_at_1", "mean"),
            val_top1=("val_recall_at_1", "mean"),
            val_top1_std=("val_recall_at_1", "std"),
            val_top1_min=("val_recall_at_1", "min"),
            val_top1_max=("val_recall_at_1", "max"),
            n_seeds=("seed", "count"),
        )
        .reset_index()
    )

    for col in [
        "train_top1",
        "val_top1",
        "val_top1_std",
        "val_top1_min",
        "val_top1_max",
    ]:
        df_table[col] = df_table[col] * 100

    df_table["gap"] = df_table["train_top1"] - df_table["val_top1"]

    return df_table


df_winner_rf = winnerTable(df_search_rf)
df_winner_tf = winnerTable(df_search_tf)
df_winner_it = winnerTable(df_search_it)

df_winner_rf.to_csv(folder_output + "validation_winners_rf.csv", index=False)
df_winner_tf.to_csv(folder_output + "validation_winners_tf.csv", index=False)
df_winner_it.to_csv(folder_output + "validation_winners_it.csv", index=False)

print(df_winner_rf.round(2))
print(df_winner_tf.round(2))
print(df_winner_it.round(2))


# ===============================================================================================
# 3. candidateTable: the mean validation top-1 of all five candidates, so the choice can be seen
# ===============================================================================================


def candidateTable(df_search):

    cols_param = [col for col in df_search.columns if col.startswith("param_")]

    df_table = (
        df_search.groupby(
            ["model", "role", "variant", "candidate"] + cols_param, sort=False
        )
        .agg(
            val_top1=("val_recall_at_1", "mean"),
            val_top1_std=("val_recall_at_1", "std"),
            selected=("selected", "first"),
        )
        .reset_index()
    )

    df_table["val_top1"] = df_table["val_top1"] * 100
    df_table["val_top1_std"] = df_table["val_top1_std"] * 100

    return df_table


df_candidates_rf = candidateTable(df_search_rf)
df_candidates_tf = candidateTable(df_search_tf)
df_candidates_it = candidateTable(df_search_it)

df_candidates = pd.concat(
    [df_candidates_rf, df_candidates_tf, df_candidates_it], ignore_index=True
)
df_candidates.to_csv(folder_output + "validation_candidates.csv", index=False)


# ===============================================================================================
# 4. scalingTable: validation top-1 of the winner per role (rows) and scaling (columns)
# ===============================================================================================


def scalingTable(df_winner, col_score, roles, variants):

    df_table = df_winner.pivot(index="role", columns="variant", values=col_score)
    df_table = df_table.reindex(index=roles, columns=variants)

    return df_table


df_scaling_rf = scalingTable(df_winner_rf, "val_top1", roles, variants)
df_scaling_tf = scalingTable(df_winner_tf, "val_top1", roles, variants)
df_scaling_it = scalingTable(df_winner_it, "val_top1", roles, variants)

df_scaling_rf.to_csv(folder_output + "validation_scaling_rf.csv")
df_scaling_tf.to_csv(folder_output + "validation_scaling_tf.csv")
df_scaling_it.to_csv(folder_output + "validation_scaling_it.csv")

print(df_scaling_rf.round(2))
print(df_scaling_tf.round(2))
print(df_scaling_it.round(2))
