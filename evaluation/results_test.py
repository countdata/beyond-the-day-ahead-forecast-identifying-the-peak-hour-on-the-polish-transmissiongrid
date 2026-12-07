import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from paths import dataloader, repoRoot, setPlotStyle, figure_width
from scipy import stats
from statsmodels.tsa.stattools import diebold_mariano_test

# ===============================================================================================
# 0. Folders and the order of the rounds
# ===============================================================================================
# NOTE: all numbers and figures of Chapter 5: SQ1 and SQ2 (blocks 5-13), SQ3 (14-18), SQ4 (19-21).
# NOTE: output names start with the sub-question: sq1_, sq2_, sq1_sq2_, sq3_, sq4_ or shared_.
#       Tables are saved as csv (..._table_...), figures only as png (..._fig_...).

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
# NOTE: the refit only uses instance normalisation, the scaling chosen on validation.
variants = ["instance_normalisation"]
seasons = ["winter", "spring", "summer", "autumn"]


# ===============================================================================================
# 1. loadTestDays: one row per test day for every round and seed of one model
# ===============================================================================================
# NOTE: test_days.csv holds the predicted hour and recall_at_1 (0 or 1) of every test day.


def loadTestDays(folder_refit, roles, variants, seeds):
    list1 = []

    # loop through each role, variant and seed
    for role in roles:
        for variant in variants:
            for seed in seeds:
                folder = f"{role}_{variant}_seed{seed}_no_weights/"
                df = pd.read_csv(folder_refit + folder + "test_days.csv")
                list1.append(df)

    df_days = pd.concat(list1, ignore_index=True)
    df_days["local_date"] = pd.to_datetime(df_days["local_date"])

    return df_days


df_days_rf = loadTestDays(
    folder_results + "RF_refit_five_seeds/", roles, variants, seeds
)
df_days_tf = loadTestDays(
    folder_results + "TST_refit_five_seeds/", roles, variants, seeds
)
df_days_it = loadTestDays(
    folder_results + "IT_refit_five_seeds/", roles, variants, seeds
)

df_days = pd.concat([df_days_rf, df_days_tf, df_days_it], ignore_index=True)


# ===============================================================================================
# 2. rankLoads: rank the hourly forecasted load per local day
# ===============================================================================================
# NOTE: the naive baseline with the 1/k rule.
# NOTE: rank_actual is already in the table. It is the label the models were trained on, so it is
#       not ranked again here.


def rankLoads(df, col_date, col_forecast):
    df_baseline = df.copy()

    # Forecast peak: tied highest loads all receive rank 1.
    df_baseline["rank_forecast"] = df_baseline.groupby(col_date)[col_forecast].rank(
        method="min", ascending=False
    )

    return df_baseline


df_hours = dataloader("random_forest_data.parquet")
df_hours = df_hours[["local_date", "hour", "seasons", "forecasted_load", "rank_actual"]]

df_baseline = rankLoads(df_hours, "local_date", "forecasted_load")


# ===============================================================================================
# 3. Forecasted rank 1 ties - each receives 1/k per day
# ===============================================================================================


def forecastTopShare(df_baseline, col_date):
    is_forecast_first = df_baseline["rank_forecast"].eq(1)
    aantal_eerste_per_dag = is_forecast_first.groupby(df_baseline[col_date]).transform(
        "sum"
    )

    df_baseline["forecast_top1_aandeel"] = (
        is_forecast_first.astype(float) / aantal_eerste_per_dag.replace(0, np.nan)
    ).fillna(0.0)

    return df_baseline


df_baseline = forecastTopShare(df_baseline, "local_date")


# ===============================================================================================
# 4. tsoPerDay: the top-1 score of the TSO baseline for every day
# ===============================================================================================
# NOTE: one row per day, the row of the observed peak hour.
#       If k forecasted hours tie for first, a correct observed peak contributes 1/k.


def tsoPerDay(df_baseline):
    df_tso = df_baseline.loc[df_baseline["rank_actual"].eq(1)].copy()

    df_tso["tso_top1"] = df_tso["forecast_top1_aandeel"]
    df_tso["local_date"] = pd.to_datetime(df_tso["local_date"])
    df_tso = df_tso[["local_date", "tso_top1"]]

    return df_tso


df_tso = tsoPerDay(df_baseline)

# check on the 2023 test days of the ID model
test_dates = df_days.loc[
    df_days["role"] == "role_id", ["local_date", "seasons"]
].drop_duplicates()
df_check = test_dates.merge(df_tso, on="local_date", how="left", validate="one_to_one")

print(df_check["tso_top1"].isna().sum())
print(df_check.groupby("seasons")["tso_top1"].agg(["count", "mean"]).reindex(seasons))
print(df_check["tso_top1"].value_counts().sort_index())

# ===============================================================================================
# 5. dailyScores: one row per model, season and test day, with ID, CS and TSO next to each other
# ===============================================================================================
# NOTE: id_top1 and cs_top1 are the share of the five seeds that picked the observed peak hour
#       on that day (0, 0.2, ..., 1). The ID model is scored on the same days as the CS model.


def dailyScores(df_days, df_tso):

    # Part 1 - average the five seeds per day
    df_day = (
        df_days.groupby(
            ["model", "role", "variant", "seasons", "local_date"], sort=False
        )
        .agg(top1=("recall_at_1", "mean"), n_seeds=("seed", "count"))
        .reset_index()
    )
    if not (df_day["n_seeds"] == 5).all():
        raise ValueError("Expected five seeds for every test day")

    # Part 2 - ID and CS of the same model on the same day
    cols = ["model", "variant", "seasons", "local_date", "top1"]

    df_id = df_day.loc[df_day["role"] == "role_id", cols]
    df_id = df_id.rename(columns={"top1": "id_top1", "variant": "id_variant"})

    df_cs = df_day.loc[df_day["role"] != "role_id", cols]
    df_cs = df_cs.rename(columns={"top1": "cs_top1", "variant": "cs_variant"})

    df_daily = df_id.merge(
        df_cs, on=["model", "seasons", "local_date"], how="left", validate="one_to_one"
    )

    # Part 3 - the TSO baseline of the same date
    df_daily = df_daily.merge(
        df_tso, on="local_date", how="left", validate="many_to_one"
    )

    if df_daily[["cs_top1", "tso_top1"]].isna().any().any():
        raise ValueError("A test day misses its CS prediction or its TSO baseline")

    df_daily = df_daily.sort_values(["model", "seasons", "local_date"]).reset_index(
        drop=True
    )

    return df_daily


df_daily = dailyScores(df_days, df_tso)
df_daily.to_csv(folder_output + "shared_daily_scores.csv", index=False)


# ===============================================================================================
# 6. contrastTable: accuracy of X and Y, their difference, interval and p-value per season
# ===============================================================================================
# NOTE: the forecast for day D is made at 10:00 on day D-1, before the peak of day D-1 is known.
#       Errors of two neighbouring days can therefore be related, which gives one lag
#       (horizon=2 in the test, h - 1 = 1). Bartlett kernel, the only one in statsmodels 0.15.0.
#       Small-sample correction of Harvey, Leybourne and Newbold (1997).


def contrastTable(df_daily, col_x, col_y, name, models, seasons):
    list1 = []

    for model in models:
        for season in seasons:
            df = df_daily.loc[
                (df_daily["model"] == model) & (df_daily["seasons"] == season)
            ]
            n_days = len(df)
            perfect = np.ones(n_days)

            # loss of Y minus loss of X, so a positive statistic favours X
            result = diebold_mariano_test(
                perfect,
                df[col_y].to_numpy(),
                df[col_x].to_numpy(),
                lags=1,
                criterion=lambda y, f: 1
                - f,  # the loss of a day is 1 minus its top-1 credit: 0 when correct and 1 when wrong.
                harvey_adj=True,
                horizon=2,  # one lag, see NOTe above
            )

            # 95% interval from the standard error behind the statistic
            difference = (df[col_x] - df[col_y]).mean()
            standard_error = difference / result.statistic
            margin = stats.t.ppf(0.975, n_days - 1) * standard_error

            list1.append(
                {
                    "comparison": name,
                    "model": model,
                    "season": season,
                    "n_test_days": n_days,
                    "x_top1": df[col_x].mean() * 100,
                    "y_top1": df[col_y].mean() * 100,
                    "difference": difference * 100,
                    "ci_lower": (difference - margin) * 100,
                    "ci_upper": (difference + margin) * 100,
                    "dm_statistic": result.statistic,
                    "p_value": result.pvalue,
                }
            )

    return pd.DataFrame(list1)


models = ["random_forest", "inception_time", "TST"]

df_sq1 = contrastTable(df_daily, "id_top1", "tso_top1", "ID - TSO", models, seasons)
df_sq2_id = contrastTable(df_daily, "cs_top1", "id_top1", "CS - ID", models, seasons)
df_sq2_tso = contrastTable(df_daily, "cs_top1", "tso_top1", "CS - TSO", models, seasons)

df_sq1.to_csv(folder_output + "sq1_table_id_vs_tso.csv", index=False)
df_sq2_id.to_csv(folder_output + "sq2_table_cs_vs_id.csv", index=False)
df_sq2_tso.to_csv(folder_output + "sq2_table_cs_vs_tso.csv", index=False)

print(df_sq1.round(3))
print(df_sq2_id.round(3))
print(df_sq2_tso.round(3))

# ===============================================================================================
# 7. confusionMatrix: true against predicted peak hour, per season, ID and CS
# ===============================================================================================
# NOTE: test_days.csv already holds the predicted hour of every test day.
#       The five seeds are counted together.


def confusionMatrix(df_days, model, seasons):

    df_pred = df_days.loc[df_days["model"] == model]

    dict_confusion = {}
    for season_name in seasons:
        # ID on the days of this season, and the CS model of this season
        df_id = df_pred.loc[
            (df_pred["role"] == "role_id") & (df_pred["seasons"] == season_name)
        ]
        df_cs = df_pred.loc[df_pred["role"] == "role_cs_" + season_name]

        for side, df_side in [("ID", df_id), ("CS", df_cs)]:
            # count every pair of true and predicted hour over the five seeds
            dict_confusion[(side, season_name)] = pd.crosstab(
                df_side["peak_hour"], df_side["predicted_hour"]
            ).reindex(index=range(24), columns=range(24), fill_value=0)

    return dict_confusion


dict_confusion_rf = confusionMatrix(df_days, "random_forest", seasons)
dict_confusion_it = confusionMatrix(df_days, "inception_time", seasons)
dict_confusion_tf = confusionMatrix(df_days, "TST", seasons)


# ===============================================================================================
# 8. plotConfusion: ID above CS, one column per season, one colour scale
# ===============================================================================================
# NOTE: the figure is as wide as the text (12.6 cm), so Word does not shrink the letters.
#       Each row adds up to 1 (share per observed hour). The red diagonal marks the correct
#       predictions. No title above the figure and little space
#       between the panels, so the panels are as large as possible. The model name is in the caption.


def plotConfusion(dict_confusion, seasons):
    hours = [8, 12, 16, 20]
    first = 8
    last = 21

    fig, axes = plt.subplots(2, 4, figsize=(figure_width, 2.85))
    for r, side in enumerate(["ID", "CS"]):
        for c, season in enumerate(seasons):
            ax = axes[r, c]
            table = dict_confusion[(side, season)]
            # share per true hour: each row adds up to 1
            table = table.div(table.sum(axis=1), axis=0).fillna(0)
            # only the hours where peaks occur
            table = table.loc[first:last, first:last]
            ax.imshow(
                table,
                cmap="Greys",
                vmin=0,
                vmax=1,
                extent=(first - 0.5, last + 0.5, last + 0.5, first - 0.5),
            )

            # red diagonal: on this line the predicted hour equals the observed hour
            ax.plot(
                [first - 0.5, last + 0.5],
                [first - 0.5, last + 0.5],
                color="#B80F0A",
                linewidth=0.6,
            )
            ax.set_xlim(first - 0.5, last + 0.5)
            ax.set_ylim(last + 0.5, first - 0.5)

            # a thin frame, and the same four hours on both axes
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_linewidth(0.5)
            ax.set_xticks(hours)
            ax.set_yticks(hours)
            ax.set_xticklabels(hours if r == 1 else [], fontsize=10)
            ax.set_yticklabels(hours if c == 0 else [], fontsize=10)
            ax.tick_params(length=2, width=0.5, pad=1.5)

            # a short tick for every hour in between, so single hours can be read
            ax.set_xticks(range(first, last + 1), minor=True)
            ax.set_yticks(range(first, last + 1), minor=True)
            ax.tick_params(which="minor", length=1, width=0.4)

            if c == 0:
                ax.set_ylabel(side, fontsize=12)
            if r == 0:
                ax.set_title(season.capitalize(), fontsize=12, fontweight="bold", pad=3)

    fig.supxlabel("Predicted peak hour", fontsize=12, y=0.0)
    fig.supylabel("Observed peak hour", fontsize=12, x=0.0)
    fig.tight_layout(pad=0.25, w_pad=0.15, h_pad=0.25)

    return fig


setPlotStyle()

fig = plotConfusion(dict_confusion_rf, seasons)
fig.savefig(folder_output + "sq1_sq2_fig_confusion_random_forest.png", dpi=360)

fig = plotConfusion(dict_confusion_it, seasons)
fig.savefig(folder_output + "sq1_sq2_fig_confusion_inception_time.png", dpi=360)

fig = plotConfusion(dict_confusion_tf, seasons)
fig.savefig(folder_output + "sq1_sq2_fig_confusion_transformer.png", dpi=360)


# ===============================================================================================
# 9. plotSeasonErrors: per season the TSO baseline, ID and CS matrices and the timing error
# ===============================================================================================
# NOTE: one figure per season and model, for Section 5.3. Three confusion matrices show which
#       hours were missed (TSO baseline, ID, CS), the strip below shows how far off they were.
# NOTE: every cell is a number of test days. For the models it is the mean over the five seeds.
#       For the TSO baseline, k tied highest forecast hours each receive 1/k of the day.
#       The shade is the share within the observed hour, the red frames mark the diagonal.


def tsoPredictions(df_baseline, test_dates):

    # the hours with the highest forecast, each with its 1/k share of the day
    df_first = df_baseline.loc[df_baseline["rank_forecast"].eq(1)].copy()
    df_first["local_date"] = pd.to_datetime(df_first["local_date"])
    df_first = df_first[["local_date", "hour", "forecast_top1_aandeel"]]
    df_first = df_first.rename(
        columns={"hour": "predicted_hour", "forecast_top1_aandeel": "weight"}
    )

    # the observed peak hour of every day
    df_peak = df_baseline.loc[df_baseline["rank_actual"].eq(1)].copy()
    df_peak["local_date"] = pd.to_datetime(df_peak["local_date"])
    df_peak = df_peak[["local_date", "hour"]].rename(columns={"hour": "peak_hour"})

    # only the test days, with their season
    df_tso_hours = test_dates.merge(df_peak, on="local_date")
    df_tso_hours = df_tso_hours.merge(df_first, on="local_date")

    return df_tso_hours


df_tso_hours = tsoPredictions(df_baseline, test_dates)


def modelPredictions(df_days, model):

    df_pred = df_days.loc[df_days["model"] == model].copy()
    df_pred["setup"] = np.where(df_pred["role"] == "role_id", "ID", "CS")

    # every seed counts for 1/5 of a day, so the cells are mean days over the seeds
    n_seeds = df_pred["seed"].nunique()
    df_pred["weight"] = 1 / n_seeds

    return df_pred


def dayTable(df_side, first, last):

    # days per observed hour (rows) and predicted hour (columns)
    table = df_side.pivot_table(
        index="peak_hour",
        columns="predicted_hour",
        values="weight",
        aggfunc="sum",
        fill_value=0,
    )
    hours = list(range(first, last + 1))
    table = table.reindex(index=hours, columns=hours, fill_value=0)

    return table


def timingShares(df_side):

    # share of the test days per size and direction of the timing error, in percent
    error = df_side["predicted_hour"] - df_side["peak_hour"]
    total = df_side["weight"].sum()

    shares = {}
    shares["early_far"] = df_side.loc[error <= -2, "weight"].sum() / total * 100
    shares["early_near"] = df_side.loc[error == -1, "weight"].sum() / total * 100
    shares["correct"] = df_side.loc[error == 0, "weight"].sum() / total * 100
    shares["late_near"] = df_side.loc[error == 1, "weight"].sum() / total * 100
    shares["late_far"] = df_side.loc[error >= 2, "weight"].sum() / total * 100

    return shares


def plotSeasonErrors(df_tso_hours, df_pred, season, filename):
    first = 8
    last = 21
    n_hours = last - first + 1
    near = "#A7A0A0"
    far = "#000000"

    hour_labels = []
    for hour in range(first, last + 1):
        hour_labels.append(str(hour))

    df_season = df_pred.loc[df_pred["seasons"] == season]
    sides = [
        ("TSO baseline", "TSO", df_tso_hours.loc[df_tso_hours["seasons"] == season]),
        ("ID", "ID", df_season.loc[df_season["setup"] == "ID"]),
        ("CS", "CS", df_season.loc[df_season["setup"] == "CS"]),
    ]

    # NOTE: 12.6 cm wide (the text width in Word) and 7.7 cm high, so less than half a page.
    #       Three matrices on one row, the timing error as a strip below them.
    fig = plt.figure(figsize=(figure_width, 3.05))
    grid = fig.add_gridspec(
        2,
        3,
        height_ratios=[1, 0.30],
        left=0.08,
        right=0.995,
        top=0.94,
        bottom=0.135,
        wspace=0.16,
        hspace=0.40,
    )

    # three confusion matrices: which hours were missed
    for p, (title, short, df_side) in enumerate(sides):
        ax = fig.add_subplot(grid[0, p])
        table = dayTable(df_side, first, last)
        # share per observed hour: each row adds up to 1
        share = table.div(table.sum(axis=1), axis=0).fillna(0)
        ax.imshow(share.to_numpy(), cmap="Greys", vmin=0, vmax=1.25)

        for i in range(n_hours):
            for j in range(n_hours):
                value = table.iloc[i, j]
                # cells that round to zero days stay empty
                if round(value) < 1:
                    continue
                # white numbers on dark cells, black numbers on light cells
                text_colour = "black"
                if share.iloc[i, j] > 0.6:
                    text_colour = "white"
                ax.text(
                    j,
                    i,
                    f"{value:.0f}",
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color=text_colour,
                )

            # red frame on the diagonal cell of this hour
            frame = plt.Rectangle(
                (i - 0.5, i - 0.5),
                1,
                1,
                fill=False,
                edgecolor="#B80F0A",
                linewidth=0.6,
            )
            ax.add_patch(frame)

        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.5)
        ax.set_xticks(range(n_hours))
        ax.set_yticks(range(n_hours))
        ax.set_xticklabels(hour_labels, fontsize=6.5)
        ax.set_yticklabels(hour_labels, fontsize=7)
        ax.tick_params(length=1.5, width=0.5, pad=1.2)
        ax.set_title(title, fontsize=11, pad=3)

        # the axis titles once: observed on the left matrix, predicted under the middle one
        if p == 0:
            ax.set_ylabel("Observed peak hour", fontsize=10.5, labelpad=2)
        if p == 1:
            ax.set_xlabel("Predicted peak hour", fontsize=10.5, labelpad=2)

    # strip below the matrices: how far off, for the same three predictors
    ax = fig.add_subplot(grid[1, 0:2])
    short_labels = []
    for k, (title, short, df_side) in enumerate(sides):
        shares = timingShares(df_side)
        short_labels.append(short)

        # too early to the left of zero, too late to the right
        ax.barh(k, -shares["early_near"], height=0.62, color=near)
        ax.barh(
            k,
            -shares["early_far"],
            left=-shares["early_near"],
            height=0.62,
            color=far,
        )
        ax.barh(k, shares["late_near"], height=0.62, color=near)
        ax.barh(k, shares["late_far"], left=shares["late_near"], height=0.62, color=far)
        # the share of correct days behind the bar
        ax.text(
            62, k, f"{shares['correct']:.0f}%", ha="right", va="center", fontsize=10
        )

    ax.axvline(0, color="#B80F0A", linewidth=0.8)
    ax.set_yticks(range(3))
    ax.set_yticklabels(short_labels, fontsize=10)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(-50, 63)
    ax.set_xticks([-40, -20, 0, 20, 40])
    ax.set_xticklabels(["40", "20", "0", "20", "40"], fontsize=10)
    ax.tick_params(axis="x", length=2, width=0.5)
    ax.set_ylim(2.55, -1.25)
    ax.spines["left"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlabel(
        "← too early    Test days (%)    too late →", fontsize=10.5, labelpad=2
    )
    ax.text(62, -0.9, "correct", ha="right", va="center", fontsize=10, style="italic")

    # the legend in the empty space right of the strip
    ax_legend = fig.add_subplot(grid[1, 2])
    ax_legend.axis("off")
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=near),
        plt.Rectangle((0, 0), 1, 1, color=far),
    ]
    ax_legend.legend(
        handles,
        ["1 hour off", "2 hours or more"],
        frameon=False,
        loc="center left",
        bbox_to_anchor=(0.0, 0.5),
        fontsize=10,
        handlelength=0.9,
        handleheight=0.8,
        labelspacing=0.4,
        title="Timing error",
        title_fontsize=10.5,
        alignment="left",
    )

    fig.savefig(folder_output + filename + ".png", dpi=360)
    plt.close(fig)


# NOTE: the Transformer figures are for the main text, RF and InceptionTime for the appendix.
# NOTE: the model name is not in the figure, it belongs in the caption.
season_models = [
    ("TST", "transformer"),
    ("random_forest", "random_forest"),
    ("inception_time", "inception_time"),
]

for model, model_file in season_models:
    df_pred = modelPredictions(df_days, model)

    for season in seasons:
        plotSeasonErrors(
            df_tso_hours,
            df_pred,
            season,
            "sq1_sq2_fig_season_errors_" + model_file + "_" + season,
        )

# ===============================================================================================
# 10. scoreTable: mean top-1 per model (rows) and season (columns), with the TSO baseline on top
# ===============================================================================================
# NOTE: all scores are in percent. id_top1 gives the table for SQ1, cs_top1 the table for SQ2.


def scoreTable(df_daily, col_score, models, seasons):

    # mean top-1 per model and season
    df_table = (
        df_daily.pivot_table(
            index="model", columns="seasons", values=col_score, aggfunc="mean"
        )
        * 100
    )
    df_table = df_table.reindex(index=models, columns=seasons)

    # the TSO baseline is the same for every model, so the days of one model are enough
    df_one = df_daily.loc[df_daily["model"] == models[0]]
    df_table.loc["TSO"] = (
        df_one.groupby("seasons")["tso_top1"].mean().reindex(seasons) * 100
    )
    df_table = df_table.reindex(["TSO"] + models)

    return df_table


df_scores_id = scoreTable(df_daily, "id_top1", models, seasons)
df_scores_cs = scoreTable(df_daily, "cs_top1", models, seasons)

df_scores_id.to_csv(folder_output + "sq1_table_scores_id.csv")
df_scores_cs.to_csv(folder_output + "sq2_table_scores_cs.csv")

print(df_scores_id.round(1))
print(df_scores_cs.round(1))

# ===============================================================================================
# 11. plotScores: top-1 per model as a bar, with the reference score as a red line (effect size)
# ===============================================================================================
# NOTE: SQ1: the bar is the ID model, the red line is the TSO baseline.
#       SQ2: the bar is the CS model, the red line is the ID model of the same algorithm.
#       The number above the bar is the difference in whole percentage points (bar minus red
#       line). The exact differences are in the tables of block 6.
#       The Diebold-Mariano test of these differences is in the tables of block 6.


def plotScores(
    df_contrast, models, model_labels, seasons, y_label, reference_label, filename
):
    setPlotStyle()

    # NOTE: one colour per model: black, grey and light grey. Red marks the reference score.
    colours = ["#000000", "#807A7A", "#A7A0A0"]

    # NOTE: one row of four panels, so the figure takes little height on the page
    plt.figure(figsize=(figure_width, 2.3))

    for i, season in enumerate(seasons):
        plt.subplot(1, 4, i + 1)
        df = df_contrast[df_contrast["season"] == season].set_index("model")

        for m, model in enumerate(models):
            row = df.loc[model]
            # bar: the top-1 of the model. red line: the reference score for this model
            plt.bar(m, row["x_top1"], width=0.7, color=colours[m])
            plt.hlines(
                row["y_top1"],
                m - 0.48,
                m + 0.48,
                color="#B80F0A",
                linewidth=1.6,
                zorder=3,
            )

            # the difference in whole percentage points, above the bar and the line
            # NOTE: a difference that rounds to zero is shown as 0, without a sign
            difference = round(row["difference"])
            if difference == 0:
                label = "0"
            else:
                label = f"{difference:+.0f}".replace("-", "−")
            position = max(row["x_top1"], row["y_top1"]) + 3
            plt.text(m, position, label, ha="center", va="bottom", fontsize=11)

        plt.title(season.capitalize(), loc="left", fontsize=12, fontweight="bold")
        plt.ylim(0, 100)
        plt.xticks(range(3), model_labels, fontsize=11)
        plt.xlim(-0.6, 2.6)
        plt.tick_params(axis="x", length=0)
        if i == 0:
            plt.yticks([0, 50, 100], fontsize=12)
            plt.ylabel(y_label, fontsize=12)
        else:
            plt.yticks([0, 50, 100], [])

    # one legend entry for the red line, below the panels
    handle = plt.Line2D([0], [0], color="#B80F0A", linewidth=1.6)
    plt.figlegend(
        [handle],
        [reference_label],
        loc="lower center",
        frameon=False,
        fontsize=12,
        handlelength=1.0,
    )

    plt.tight_layout(rect=(0, 0.1, 1, 1), w_pad=0.6)
    plt.savefig(folder_output + filename + ".png", dpi=360)


# RF = Random Forest, IT = InceptionTime, TST = Transformer
score_labels = ["RF", "IT", "TST"]

plotScores(
    df_sq1,
    models,
    score_labels,
    seasons,
    "ID top-1 (%)",
    "TSO baseline",
    "sq1_fig_id_vs_tso",
)
plotScores(
    df_sq2_id,
    models,
    score_labels,
    seasons,
    "CS top-1 (%)",
    "ID model",
    "sq2_fig_cs_vs_id",
)
plotScores(
    df_sq2_tso,
    models,
    score_labels,
    seasons,
    "CS top-1 (%)",
    "TSO baseline",
    "sq2_fig_cs_vs_tso",
)

# ===============================================================================================
# 12. hourErrorGroups: share of test days per size and direction of the hour error
# ===============================================================================================
# NOTE: error = predicted hour minus true peak hour. Negative is too early, positive is too late.
#       Shares are in percent of the test days, over the five seeds.


def hourErrorGroups(df_days):

    df_pred = df_days.copy()
    df_pred["setup"] = np.where(df_pred["role"] == "role_id", "ID", "CS")

    error = df_pred["predicted_hour"] - df_pred["peak_hour"]
    df_pred["group"] = "correct"
    df_pred.loc[error == -1, "group"] = "1 hour early"
    df_pred.loc[error <= -2, "group"] = "2+ hours early"
    df_pred.loc[error == 1, "group"] = "1 hour late"
    df_pred.loc[error >= 2, "group"] = "2+ hours late"

    # share of the test days per group, in percent
    df_groups = (
        pd.crosstab(
            [df_pred["model"], df_pred["setup"], df_pred["seasons"]],
            df_pred["group"],
            normalize="index",
        )
        * 100
    )
    df_groups = df_groups[
        ["2+ hours early", "1 hour early", "correct", "1 hour late", "2+ hours late"]
    ]

    return df_groups.reset_index()


df_groups = hourErrorGroups(df_days)
df_groups.to_csv(folder_output + "sq1_sq2_table_hour_errors.csv", index=False)

print(df_groups.round(1))
# ===============================================================================================
# 13. seedSpread: test top-1 per seed, and the standard deviation of the five seeds per season
# ===============================================================================================
# NOTE: the SD shows how much the test score changes with the training seed.
#       All scores are in percent.


def seedSpread(df_days):

    df_kept = df_days.copy()
    df_kept["setup"] = np.where(df_kept["role"] == "role_id", "ID", "CS")

    # Part 1 - one score per model, setup, season and seed
    df_seed = (
        df_kept.groupby(["model", "setup", "seasons", "seed"], sort=False)[
            "recall_at_1"
        ]
        .mean()
        .mul(100)
        .reset_index(name="test_top1")
    )

    # Part 2 - mean and standard deviation over the five seeds
    df_spread = (
        df_seed.groupby(["model", "setup", "seasons"], sort=False)
        .agg(
            test_top1_mean=("test_top1", "mean"),
            test_top1_std=("test_top1", "std"),
            test_top1_min=("test_top1", "min"),
            test_top1_max=("test_top1", "max"),
        )
        .reset_index()
    )

    return df_seed, df_spread


df_seed, df_spread = seedSpread(df_days)
df_spread.to_csv(folder_output + "sq1_sq2_table_seed_spread.csv", index=False)

print(df_spread.round(1))


# ===============================================================================================
# 14. loadImportance: the summary per feature group for every refit and test season of one model
# ===============================================================================================
# NOTE: SQ3. Reads the permutation importance on the test days of 2023, saved by the three refit
#       scripts (10 repeats per feature group). The ID model is scored per season, so it can be
#       compared with the CS model that never saw that season.
# NOTE: importance = drop in test top-1 accuracy when a feature group is shuffled between days.


def loadImportance(folder_refit, roles, variants, seeds, seasons):
    list1 = []

    for role in roles:

        # role_id has a folder per season, a CS role only has its own season
        if role == "role_id":
            seasons_role = seasons
        else:
            seasons_role = [role.replace("role_cs_", "")]

        for variant in variants:
            for seed in seeds:
                for season in seasons_role:
                    folder = f"{role}_{variant}_seed{seed}_no_weights/"
                    filename = (
                        f"test_permutation/{season}/permutation_importance_summary.csv"
                    )
                    df = pd.read_csv(folder_refit + folder + filename)
                    list1.append(df)

    df_importance = pd.concat(list1, ignore_index=True)

    # ID or CS, so the two can be put next to each other per season
    df_importance["setup"] = np.where(df_importance["role"] == "role_id", "ID", "CS")

    return df_importance


df_importance_rf = loadImportance(
    folder_results + "RF_refit_five_seeds/", roles, variants, seeds, seasons
)
df_importance_tf = loadImportance(
    folder_results + "TST_refit_five_seeds/", roles, variants, seeds, seasons
)
df_importance_it = loadImportance(
    folder_results + "IT_refit_five_seeds/", roles, variants, seeds, seasons
)

df_importance = pd.concat(
    [df_importance_rf, df_importance_tf, df_importance_it], ignore_index=True
)


# ===============================================================================================
# 15. importanceTable: mean drop per feature group, over the repeats and the five seeds
# ===============================================================================================
# NOTE: drop_recall_at_1_mean is the mean of the 10 repeats of one refit. The table below gives
#       the mean and the standard deviation of that value over the five seeds, in percentage
#       points.


def importanceTable(df_importance):

    df_table = (
        df_importance.groupby(
            ["model", "variant", "test_season", "setup", "feature_group"], sort=False
        )
        .agg(
            drop_top1_mean=("drop_recall_at_1_mean", "mean"),
            drop_top1_std=("drop_recall_at_1_mean", "std"),
            n_seeds=("seed", "count"),
            n_days=("n_days", "first"),
        )
        .reset_index()
    )

    df_table["drop_top1_mean"] = df_table["drop_top1_mean"] * 100
    df_table["drop_top1_std"] = df_table["drop_top1_std"] * 100

    return df_table


df_importance_table = importanceTable(df_importance)
df_importance_table.to_csv(
    folder_output + "sq3_table_importance_per_season.csv", index=False
)


# ===============================================================================================
# 16. shiftTable: ID and CS next to each other, and the difference
# ===============================================================================================
# NOTE: cs_minus_id > 0 means the CS model leans more on that feature group in the unseen season
#       than the ID model does in the same season.


def shiftTable(df_table):

    df_shift = df_table.pivot(
        index=["model", "variant", "test_season", "feature_group"],
        columns="setup",
        values="drop_top1_mean",
    ).reset_index()

    df_shift["cs_minus_id"] = df_shift["CS"] - df_shift["ID"]

    return df_shift


df_importance_shift = shiftTable(df_importance_table)
df_importance_shift.to_csv(
    folder_output + "sq3_table_importance_cs_vs_id.csv", index=False
)


# ===============================================================================================
# 17. importanceMean: mean drop over the four seasons, per model, setup and feature group
# ===============================================================================================
# NOTE: the table per season stays in sq3_table_importance_per_season.csv, for the appendix.


def importanceMean(df_table, variant):

    df_variant = df_table.loc[df_table["variant"] == variant]

    df_mean = (
        df_variant.groupby(["model", "setup", "feature_group"], sort=False)[
            "drop_top1_mean"
        ]
        .mean()
        .reset_index()
    )

    return df_mean


df_importance_mean = importanceMean(df_importance_table, "instance_normalisation")
df_importance_mean.to_csv(folder_output + "sq3_table_importance.csv", index=False)

print(
    df_importance_mean.pivot(
        index="feature_group", columns=["model", "setup"], values="drop_top1_mean"
    ).round(1)
)


# ===============================================================================================
# 18. plotImportance: heatmap of the drop in top-1 accuracy, per feature group, model and setup
# ===============================================================================================
# NOTE: rows are the feature groups, columns are ID and CS for each model, in the same order
#       for RF, IT and TST. One grey scale for all cells, so the same tint means the same drop.
#       The colour bar on the right shows that scale.
#       The number in each cell is the drop in test top-1 accuracy, in points (block 17).
#       The axis title goes in the caption. The combination of the forecast and past load
#       groups is described in the text, not in the figure.


def plotImportance(df_mean, models, model_labels, groups, group_labels, filename):

    # NOTE: white to black over the grey tints of the palette
    cmap = LinearSegmentedColormap.from_list(
        "greys", ["#FFFFFF", "#D1D1D4", "#A7A0A0", "#807A7A", "#000000"]
    )

    columns = [(model, setup) for model in models for setup in ["ID", "CS"]]
    table = df_mean.pivot_table(
        index="feature_group", columns=["model", "setup"], values="drop_top1_mean"
    )
    values = table.reindex(groups)[columns].to_numpy()

    # NOTE: the darkest tint is the largest drop in the figure, so the scale is shared
    vmax = values.max()

    # x positions with a white gap between the models
    x = np.array([0, 1, 2.25, 3.25, 4.5, 5.5])
    y = np.arange(len(groups))

    fig, ax = plt.subplots(figsize=(figure_width, 2.1))

    for i in range(len(groups)):
        for j in range(len(columns)):
            value = values[i, j]
            ax.add_patch(
                plt.Rectangle(
                    (x[j] - 0.5, y[i] - 0.5),
                    1,
                    1,
                    color=cmap(max(value, 0) / vmax),
                    linewidth=0,
                )
            )
            # NOTE: + 0.0 turns -0.0 into 0.0. White text on the dark cells
            label = f"{round(value, 1) + 0.0:.1f}".replace("-", "−")
            colour = "#FFFFFF" if value > vmax / 2 else "#000000"
            ax.text(
                x[j], y[i], label, ha="center", va="center", fontsize=10, color=colour
            )

    ax.set_xlim(-0.5, 6)
    ax.set_ylim(len(groups) - 0.5, -0.5)

    # ID and CS above the columns, the model name above each pair
    ax.set_xticks(x)
    ax.set_xticklabels(["ID", "CS"] * len(models), fontsize=10)
    ax.xaxis.tick_top()
    ax.set_yticks(y)
    ax.set_yticklabels(group_labels, fontsize=10.5)
    ax.tick_params(length=0)
    for k, label in enumerate(model_labels):
        ax.text(
            (x[2 * k] + x[2 * k + 1]) / 2,
            -1.25,
            label,
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
        )
    for spine in ax.spines.values():
        spine.set_visible(False)

    # colour bar: the tint of a cell shows the size of the drop, on the same scale for all cells
    mappable = plt.cm.ScalarMappable(norm=Normalize(vmin=0, vmax=vmax), cmap=cmap)
    colour_bar = fig.colorbar(mappable, ax=ax, fraction=0.035, pad=0.02, aspect=18)
    colour_bar.set_label("Drop in top-1 (points)", fontsize=10)
    colour_bar.set_ticks([0, 10, 20])
    colour_bar.ax.tick_params(labelsize=9.5, length=2, width=0.5)
    colour_bar.outline.set_linewidth(0.5)
    fig.tight_layout(pad=0.3)
    fig.savefig(folder_output + filename + ".png", dpi=360)


feature_groups = ["tso_forecast", "past_load", "temperature", "humidity", "is_weekend"]
feature_group_labels = [
    "TSO forecast",
    "Past load",
    "Temperature",
    "Humidity",
    "Weekend",
]

plotImportance(
    df_importance_mean,
    models,
    ["RF", "IT", "TST"],
    feature_groups,
    feature_group_labels,
    "sq3_fig_importance",
)


# ===============================================================================================
# 19. temperatureScores: top-1 on cold, middle and warm test days
# ===============================================================================================
# NOTE: Cold is below P10 and warm is above P90 of the daily mean temperature of the same season.
#       The thresholds use the years before 2023, so the test year does not set its own thresholds.


def temperatureScores(df_hours, df_daily, lower, upper):

    # Part 1 - mean temperature per day
    daily = (
        df_hours.groupby(["local_date", "seasons", "seasonal_year"])["temperature_c"]
        .mean()
        .reset_index(name="temperature")
    )
    daily["local_date"] = pd.to_datetime(daily["local_date"])

    # Part 2 - lower and upper threshold per season, from the years before 2023
    past = daily[daily["seasonal_year"] < 2023]
    threshold_lower = past.groupby("seasons")["temperature"].quantile(lower)
    threshold_upper = past.groupby("seasons")["temperature"].quantile(upper)

    # Part 3 - give every test day its temperature and its group
    df = df_daily.merge(daily[["local_date", "temperature"]], on="local_date")
    df["temperature_group"] = "Middle"
    df.loc[
        df["temperature"] < df["seasons"].map(threshold_lower), "temperature_group"
    ] = "Cold"
    df.loc[
        df["temperature"] > df["seasons"].map(threshold_upper), "temperature_group"
    ] = "Warm"
    # the two thresholds of the season on every day, for the figure of block 21
    df["p10"] = df["seasons"].map(threshold_lower)
    df["p90"] = df["seasons"].map(threshold_upper)

    # Part 4 - mean top-1 with a bootstrap interval over the days of each group
    rows = []
    for keys, part in df.groupby(["model", "seasons", "temperature_group"]):
        row = {
            "model": keys[0],
            "season": keys[1],
            "group": keys[2],
            "n_days": len(part),
        }

        for col in ["tso_top1", "id_top1", "cs_top1"]:
            result = stats.bootstrap(
                (part[col].to_numpy(),),
                np.mean,
                n_resamples=999,
                confidence_level=0.95,
                method="percentile",
                random_state=42,
            )
            row[col] = part[col].mean() * 100
            row[col + "_lower"] = result.confidence_interval.low * 100
            row[col + "_upper"] = result.confidence_interval.high * 100

        rows.append(row)

    return pd.DataFrame(rows), df


# NOTE: P10 and P90 of the daily mean temperature per season, as in SQ4 and the EDA.
df_temperature, df_temperature_days = temperatureScores(
    dataloader("random_forest_data.parquet"), df_daily, 0.1, 0.9
)
df_temperature.to_csv(folder_output + "sq4_table_scores.csv", index=False)

print(df_temperature.round(1).to_string())


# ===============================================================================================
# 20. temperatureContrast: cold or warm days against the middle days of the same season
# ===============================================================================================
# NOTE: the difference is the mean top-1 of the cold or warm days minus that of the middle days.
#       The interval comes from a bootstrap over days: both groups are resampled separately.


def meanDifference(group, middle):
    return group.mean() - middle.mean()


def temperatureContrast(df_days, contrasts, models):

    rows = []
    for season, group in contrasts:
        for model in models:

            # Part 1 - the days of this model and season, split into the two groups
            part = df_days[(df_days["model"] == model) & (df_days["seasons"] == season)]
            days_group = part[part["temperature_group"] == group]
            days_middle = part[part["temperature_group"] == "Middle"]

            row = {
                "season": season,
                "group": group,
                "model": model,
                "n_group": len(days_group),
                "n_middle": len(days_middle),
            }

            # Part 2 - difference and its 95% interval for TSO, ID and CS
            for col in ["tso_top1", "id_top1", "cs_top1"]:
                result = stats.bootstrap(
                    (days_group[col].to_numpy(), days_middle[col].to_numpy()),
                    meanDifference,
                    n_resamples=999,
                    confidence_level=0.95,
                    method="percentile",
                    vectorized=False,
                    random_state=42,
                )
                row[col] = meanDifference(days_group[col], days_middle[col]) * 100
                row[col + "_lower"] = result.confidence_interval.low * 100
                row[col + "_upper"] = result.confidence_interval.high * 100

            rows.append(row)

    return pd.DataFrame(rows)


# NOTE: all eight contrasts: cold and warm against typical, in every season
contrasts = [
    ("winter", "Cold"),
    ("winter", "Warm"),
    ("spring", "Cold"),
    ("spring", "Warm"),
    ("summer", "Cold"),
    ("summer", "Warm"),
    ("autumn", "Cold"),
    ("autumn", "Warm"),
]

df_temperature_contrast = temperatureContrast(df_temperature_days, contrasts, models)
df_temperature_contrast.to_csv(folder_output + "sq4_table_differences.csv", index=False)

print(df_temperature_contrast.round(1).to_string())

# ===============================================================================================
# 21. plotTemperatureSeason: temperature of 2023 against the P10-P90 band, one figure per season
# ===============================================================================================
# NOTE: the grey band is P10-P90 of the daily mean temperature in 2016-2022.
#       Red points are the cold and warm test days, outside the band.
#       Font sizes come from setPlotStyle().
# NOTE: the SQ4 figure uses 12 pt and bold panel titles, on top of setPlotStyle()
plt.rcParams.update(
    {
        "font.size": 12,
        "font.weight": "normal",
        "axes.labelweight": "normal",
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 12,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
    }
)


def plotTemperatureSeason(df_days, season, model, filename):

    # NOTE: one long, low figure per season
    plt.figure(figsize=(figure_width, 1.35))

    # one row per day: the temperature is the same for every model
    df_season = df_days[(df_days["seasons"] == season) & (df_days["model"] == model)]
    df_season = df_season.sort_values("local_date").reset_index(drop=True)
    p10 = df_season["p10"].iloc[0]
    p90 = df_season["p90"].iloc[0]
    day = np.arange(1, len(df_season) + 1)
    temperature = df_season["temperature"].to_numpy()
    outside = (temperature < p10) | (temperature > p90)

    plt.axhspan(p10, p90, color="#D1D1D4", alpha=0.6, linewidth=0)
    plt.plot(day, temperature, color="#000000", linewidth=0.7)
    plt.scatter(day[outside], temperature[outside], s=5, color="#B80F0A", zorder=3)

    # the season name above the figure, on the left
    plt.title(season.capitalize(), loc="left", fontsize=10.5, fontweight="bold", pad=2)
    plt.xlim(0.5, len(day) + 0.5)
    plt.xticks([1, 16, 31, 46, 61, 76, 91], fontsize=10)
    plt.yticks(fontsize=10)
    plt.locator_params(axis="y", nbins=3)
    plt.tick_params(length=2, width=0.5)
    plt.xlabel("Day of the season", fontsize=10.5)
    plt.ylabel("°C", fontsize=10.5)

    plt.tight_layout(pad=0.3)
    plt.savefig(folder_output + filename + ".png", dpi=360)


# one figure per season
for season in seasons:
    plotTemperatureSeason(
        df_temperature_days, season, "TST", "sq4_fig_temperature_" + season
    )
