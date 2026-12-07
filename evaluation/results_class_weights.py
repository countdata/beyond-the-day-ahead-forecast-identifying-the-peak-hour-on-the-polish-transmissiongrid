import os

import pandas as pd
import numpy as np
from paths import dataloader, repoRoot

# pd.set_option("display.float_format", "{:.4f}".format)

folder_results = repoRoot() + "results/"
folder_output = repoRoot() + "results/evaluation/"
os.makedirs(folder_output, exist_ok=True)

# ===============================================================================================
# 1. Read validation no_weights vs balanced scores
# ===============================================================================================
# NOTE: validation_scores.csv holds the 24 hourly scores of every validation day.


def loadValidationScores(folder_tune, seeds, roles, variants):
    list1 = []

    # loop through each seed, role, variant, and weight option
    for seed in seeds:
        for role in roles:
            for variant in variants:
                for weight in ("balanced", "no_weights"):
                    folder = f"{role}_{variant}_seed{seed}_{weight}/"
                    df = dataloader(folder_tune + folder + "validation_scores.csv")
                    list1.append(df)

    return pd.concat(list1, ignore_index=True)


seeds = [42, 555, 666, 777, 888]
roles = [
    "role_id",
    "role_cs_winter",
    "role_cs_spring",
    "role_cs_summer",
    "role_cs_autumn",
]
variants = ["raw", "minmax", "standardised", "instance_normalisation"]

df_scores_it = loadValidationScores(
    folder_results + "IT_tune_five_seeds/", seeds, roles, variants
)
df_scores_tf = loadValidationScores(
    folder_results + "TF_tune_five_seeds/", seeds, roles, variants
)
df_scores_rf = loadValidationScores(
    folder_results + "RF_tune_five_seeds/", seeds, roles, variants
)


# ===============================================================================================
# 2. compareClassWeights: compare the recall@1 score for balanced and no_weights models.
# ===============================================================================================


def compareClassWeights(df_tf, weights, score):
    class_weights = df_tf.loc[df_tf[weights] == "balanced"]
    no_weights = df_tf.loc[df_tf[weights] == "no_weights"]

    day_keys = ["model", "role", "variant", "seed", "local_date"]

    # Select the highest scoring hour per day.
    # If scores are tied, keep the later hour.
    class_weights = class_weights.sort_values(
        [score, "hour"], ascending=False
    ).drop_duplicates(day_keys)

    no_weights = no_weights.sort_values(
        [score, "hour"], ascending=False
    ).drop_duplicates(day_keys)

    # Pair the predictions for the same validation day and configuration.
    df_daily = class_weights.merge(
        no_weights,
        on=day_keys,
        validate="one_to_one",
        suffixes=("_balanced", "_no_weights"),
    )

    # Calculate the Recall@1 difference in percentage points.
    df_daily["effect_size"] = (
        np.subtract(
            df_daily["is_peak_balanced"].astype(int),
            df_daily["is_peak_no_weights"].astype(int),
        )
        * 100
    )

    # Average the paired validation days per model.
    df_model = (
        df_daily.groupby(["model"])[
            ["is_peak_no_weights", "is_peak_balanced", "effect_size"]
        ]
        .mean()
        .reset_index()
    )

    df_model = df_model.rename(
        columns={
            "is_peak_no_weights": "no_weights",
            "is_peak_balanced": "weights",
            "effect_size": "difference",
        }
    )

    df_model["no_weights"] = df_model["no_weights"] * 100
    df_model["weights"] = df_model["weights"] * 100

    df_scale = df_daily.groupby(["model", "role", "variant"])["effect_size"].mean()

    return df_model, df_scale


tf_diff, df_scale_tf = compareClassWeights(df_scores_tf, "class_weights", "score")
rf_diff, df_scale_rf = compareClassWeights(df_scores_rf, "class_weights", "score")
it_diff, df_scale_it = compareClassWeights(df_scores_it, "class_weights", "score")
df_val = pd.concat([tf_diff, rf_diff, it_diff], ignore_index=True)

print(df_val.round(2))


# ===============================================================================================
# 3. summariseClassWeights: the difference per role (rows) and scaling (columns)
# ===============================================================================================


def summariseClassWeights(df_scale, roles):
    # Show the mean Recall@1 difference in percentage points.
    df_summary = df_scale.reset_index()
    df_summary = df_summary.pivot(
        index="role",
        columns=["model", "variant"],
        values="effect_size",
    )

    df_summary = df_summary.reindex(roles)
    # Average the Recall@1 differences across the five conditions.
    df_summary.loc["Mean"] = df_summary.mean()

    return df_summary


# Combine the scale-level outputs from compareClassWeights.
df_scale = pd.concat([df_scale_rf, df_scale_tf, df_scale_it])

df_summary = summariseClassWeights(df_scale, roles)
df_summary.to_csv(folder_output + "validation_class_weights_by_scaler.csv")

print(df_summary.round(2))

# The mean difference per model, every role and scaling with equal weight.
df_model_mean = df_scale.groupby("model").mean()
df_model_mean.to_csv(folder_output + "validation_class_weights.csv")

print(df_model_mean.round(2))
